"""Preserve the planner and experience pool. Pin only the generation context."""

import copy
import json
import math
import sys
from types import SimpleNamespace

import numpy as np

from ahd.bindings import refine_regions as layout
from ahd.contracts import UP, check
from ahd.enhancement import Span, select


def user_spans(messages, raw):
    """Leave the upstream prompt intact. Only highlight real retrieved experience."""
    user = messages[1]["content"]
    for field in raw:
        if field["message_index"] != 1:
            continue
        start, end, kind = field["start"], field["end"], field["group"]
        if kind != "reflection":
            yield Span(1, start, end, kind)
            continue
        # process_memories joins one serialized item per line. A single retrieval
        # may contain both useful items and the upstream JSON-error placeholder.
        for line in user[start:end].split("\n"):
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                item = line.strip()
            failed = isinstance(item, dict) and item.get("summary") == (
                "Trajectory analysis unavailable due to invalid LLM output."
            )
            if item and not failed:
                yield Span(1, start, start + len(line), kind)
            start += len(line) + 1


def operator_check(reply):
    """The upstream logger formats confidence as a float before applying a decision."""
    if not reply or not isinstance(reply.get("needs_improvement"), bool):
        return None
    try:
        confidence = float(reply["confidence"])
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(confidence):
        return None
    return dict(reply, confidence=confidence)


def run(s, problem, settings, work):
    sys.path.insert(0, str(UP / "RefineEvo-main"))
    from evo_agent import EvoAgent
    from planner_interface import PlannerInterface
    from pool_interface import ExperiencePool, JSONMemoryBackend
    from utils.utils import AttrDict

    pc = AttrDict(**problem)
    paths = SimpleNamespace(
        run_dir=work,
        iter_dir=work / "generations",
        best_dir=work / "best",
        logs_dir=work / "logs",
        llm_logs_dir=work / "calls",
        summary_path=work / "summary.json",
    )
    for p in (paths.iter_dir, paths.best_dir, paths.logs_dir, paths.llm_logs_dir):
        p.mkdir()
    cfg = SimpleNamespace(
        problem=pc,
        pop_size=settings["population"],
        init_pop_size=settings["initial"],
        n_pop=settings["generations"],
        timeout=1200 * len(s.instances),
        paths=paths,
        diversify_init_pop=True,
    )
    if s.policy.groups == 1:
        check(cfg.pop_size == s.policy.branches == 5, "RefineEvo requires five slots in both arms")


    class Planner(PlannerInterface):
        def _query_llm_for_strategy(self, stats, generation):
            before = s.spent
            try:
                decision = super()._query_llm_for_strategy(stats, generation)
            except (json.JSONDecodeError, IndexError, KeyError, TypeError) as exc:
                # Upstream indexes json.loads(response)[0] before its own fallback.
                # Never swallow a template, transport or budget error before a reply.
                if s.spent == before:
                    raise
                s.records.append(dict(planner_fallback=type(exc).__name__, calls=s.spent))
                return self._heuristic_decision()
            return decision

        def _query_llm_for_operator_check(self, operator_id, perf_history, population=None):
            return operator_check(
                super()._query_llm_for_operator_check(operator_id, perf_history, population)
            )

        def _query_llm_for_improvement(self, operator_id, context_dict):
            result = super()._query_llm_for_improvement(operator_id, context_dict)
            if result:
                description = result["new_description"]
                if not isinstance(description, str) or not description.strip():
                    return None
            return result

    class Local:
        def __init__(self, phase):
            self.phase = phase

        def _chat_completion_api(self, messages, temperature=1.0, **kwargs):
            if self.phase != "generation" or s.initializing:
                return s.issue(messages, self.phase, self.phase, temperature)
            op, parents, memories = s.operating
            raw = layout.spans(messages, evo.operators, op, parents, memories)
            spans = list(user_spans(messages, raw))
            # Keep the task itself separate from the interface in the system text.
            system = messages[0]["content"]
            for text, kind in [(pc.description, "task"), (evo.operators.func_desc, "interface")]:
                at = system.index(text)
                spans.append(Span(0, at, at + len(text), kind))
            at = system.index("## OUTPUT FORMAT REQUIREMENTS")
            spans.append(Span(0, at, len(system), "interface"))
            return s.issue(
                messages,
                op,
                self.phase,
                temperature,
                spans,
                s.context,
                s.branch,
                [x["id"]["uid"] for x in parents],
            )

    class Embed:
        def encode(self, text):
            req = dict(embed=text)
            result = s.event("embedding", req, lambda: s.backend(req))
            return np.asarray(result["vector"], dtype=np.float32)

    backend = JSONMemoryBackend(str(work / "memory.json"))
    pool = ExperiencePool(
        backend, Local("reflection"), Embed(), problem_cfg=pc, experience_filter="all"
    )
    planner = Planner(Local("planning"), pc, work / "prompts/common")
    agent = EvoAgent(cfg, str(work), Local("generation"), pool, planner)
    evo = agent.evo
    evo.n_proc = 1
    original = evo.get_algorithm
    get_child = evo.get_offspring
    operate = evo.operators.operate
    native_select = evo.select
    retrieve = pool.retrieve_memories

    def frozen_init():
        row = s.initial_bank[s.slot]
        return row["code"], row["algorithm"]

    evo.operators.init = frozen_init
    make_id = evo._make_individual_id

    def identify(operator, parents=None):
        # Retries may consume native IDs. Keep the last allocation before scoring,
        # even when the budget runs out during the subsequent experience update.
        identity = make_id(operator, parents)
        s.identify(identity["uid"], agent.generation, operator)
        return identity

    evo._make_individual_id = identify

    def initialization():
        # The bank has eight entries, independent of the five evolution slots.
        s.cycle += 1
        s.slot = 0
        result = [child([], "init")[1] for _ in s.initial_bank]
        if not any(row["status"] == "ok" for row in s.candidates):
            from ahd.enhancement import SelectionStop

            raise SelectionStop("no valid initial candidate")
        s.initializing = False
        return result

    evo.population_init = initialization

    def observed(op, parents, memories):
        s.operating = op, parents, memories
        return operate(op, parents, memories)

    def child(pop, op):
        fixed = s.expanded and op != "init"
        k = s.policy.branches if fixed else 1
        s.branch = s.slot % k
        s.context = f"{s.cycle}/{op}/{s.slot // k}"
        if fixed:
            if s.branch == 0:
                s.retrieval = None

            def pinned(pool_, m):
                parents = s.fixed[s.slot // k]
                check(len(parents) == m, "RefineEvo parent arity")
                return copy.deepcopy(parents)

            def snapshot(*args, **kwargs):
                if s.retrieval is None:
                    s.retrieval = copy.deepcopy(retrieve(*args, **kwargs))
                return copy.deepcopy(s.retrieval)

            evo.select = pinned
            pool.retrieve_memories = snapshot
        before = len(s.candidates)
        try:
            value = get_child(pop, op)
            if len(s.candidates) == before:
                s.score(None)
            return value
        finally:
            evo.select = native_select
            pool.retrieve_memories = retrieve
            s.slot += 1

    def batch(pop, op):
        s.cycle += 1
        s.slot = 0
        count = evo.pop_size
        if op != "init" and s.expanded:
            width = evo.operators.op_nparents_dict[op]

            def draw():
                return [
                    [(x["id"]["uid"], x["code"]) for x in native_select(pop, width)]
                    for _ in range(s.policy.groups)
                ]

            groups, s.rejected = select(draw, [width] * s.policy.groups)
            table = {x["id"]["uid"]: x for x in pop}
            s.fixed = [[table[u] for u, _ in group] for group in groups]
            s.selected([[u for u, _ in g] for g in groups], s.cycle)
            evo.pop_size = s.policy.groups * s.policy.branches
        try:
            if op != "init":
                s.ledger.reserve(evo.pop_size)
            return original(pop, op)
        finally:
            evo.pop_size = count

    evo.operators.operate = observed
    evo.get_offspring = child
    evo.get_algorithm = batch
    evo._run_code = s.score
    agent.evolve()
