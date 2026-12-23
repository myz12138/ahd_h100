"""Instrument official EoH. Keep its population manager, parser and retry policy."""

import sys

from ahd.bindings import INPUTS, OUTPUTS, extract_pair
from ahd.contracts import UP, check
from ahd.enhancement import Span, select
from ahd.tasks import FSSP_SUPPORT, load


def run(s, problem, settings, work, fields):
    sys.path.insert(0, str(UP / "eoh/eoh/src"))
    from eoh.methods.eoh import eoh as engine
    from eoh.methods.eoh import eoh_evolution as evo
    from eoh.methods.eoh.eoh_interface_EC import InterfaceEC
    from eoh.methods.management import pop_greedy
    from eoh.methods.selection import prob_rank
    from eoh.utils.getParas import Paras

    task = s.spec.task
    layout = load(FSSP_SUPPORT / "eoh_src/regions.py")

    class Prompts:
        def get_task(self):
            return problem["description"]

        def get_func_name(self):
            return problem["func_name"]

        def get_func_inputs(self):
            return INPUTS[task]

        def get_func_outputs(self):
            return OUTPUTS.get(task, ["scores"])

        def get_inout_inf(self):
            return fields

        def get_other_inf(self):
            # The upstream parser rebuilds the final return from these names.
            names = ", ".join(self.get_func_outputs())
            return (
                f"Assign the output to the named variable(s) and end the function with "
                f"`return {names}`. Place any imports before the function definition."
            )

    class Problem:
        prompts = Prompts()

        def evaluate(self, code):
            return s.score(code)

    class Local:
        def __init__(self, *args, **kwargs):
            pass

        def get_response(self, prompt):
            ec = s.ec
            op = ec.op
            parents = ec.parents
            messages = [dict(role="user", content=prompt)]
            spans = []
            if op != "i1":
                raw = layout.spans(prompt, ec.evol, parents, op)
                spans = [Span(0, x["start"], x["end"], x["group"]) for x in raw]
            return s.issue(
                messages,
                op,
                "generation",
                1.0,
                spans,
                ec.context,
                ec.branch,
                [x["uid"] for x in parents],
            )

    if task == "vrptw_lns":

        class Pair(evo.Evolution):
            def _get_alg(self, prompt_content):
                answer = Local().get_response(prompt_content)
                return extract_pair(answer), answer.split("```")[0].strip().strip("{}")

            def get_pair(self, text):
                # Keep the native operator instruction and replace single-function contract.
                idx = text.index("implement it in Python")
                return text[:idx] + "implement it in Python as two functions. " + fields

        for name in (
            "get_prompt_i1",
            "get_prompt_e1",
            "get_prompt_e2",
            "get_prompt_m1",
            "get_prompt_m2",
        ):
            native = getattr(evo.Evolution, name)
            setattr(Pair, name, lambda self, *a, fn=native: self.get_pair(fn(self, *a)))
        import eoh.methods.eoh.eoh_interface_EC as ec_module

        ec_module.Evolution = Pair

    class Observed(InterfaceEC):
        def _get_alg(self, pop, operator):
            if operator == "i1":
                row = s.initial_bank[(s.cycle - 1) * self.pop_size + self.slot]
                return None, dict(code=row["code"], algorithm=row["algorithm"],
                                  objective=None, other_inf=None)
            return super()._get_alg(pop, operator)

        def get_algorithm(self, pop, op):
            if op != "i1" and not pop:
                from ahd.enhancement import SelectionStop

                raise SelectionStop("empty population at " + op)
            s.ec = self
            self.op = op
            s.initializing = op == "i1"
            self.slot = 0
            s.cycle += 1
            old = self.pop_size
            if s.expanded and not s.initializing:
                width = self.m if op in ("e1", "e2") else 1
                size = s.policy.groups

                def draw():
                    return [
                        [(x["uid"], x["code"]) for x in self.select.parent_selection(pop, width)]
                        for _ in range(size)
                    ]

                groups, s.rejected = select(draw, [width] * size)
                table = {x["uid"]: x for x in pop}
                self.fixed = [[table[u] for u, _ in group] for group in groups]
                s.selected([[u for u, _ in g] for g in groups], s.cycle)
                self.pop_size = size * s.policy.branches
            try:
                if not s.initializing:
                    s.ledger.reserve(self.pop_size)
                result = super().get_algorithm(pop, op)
                check(len(result[1]) == self.pop_size, "EoH batch incomplete")
                if op == "m2":
                    s.completed_generations += 1
                return result
            finally:
                self.pop_size = old

        def get_offspring(self, pop, operator):
            self.parents = []
            uid = f"{s.cycle}/{self.slot}"
            s.identify(uid, 0 if s.initializing else s.completed_generations + 1, operator)
            fixed = s.expanded and not s.initializing
            k = s.policy.branches if fixed else 1
            self.context = f"{s.cycle}/{operator}/{self.slot // k}"
            self.branch = self.slot % k
            original = self.select

            def choose(pool, m):
                self.parents = (
                    self.fixed[self.slot // k] if fixed else original.parent_selection(pool, m)
                )
                check(len(self.parents) == m, "EoH parent arity")
                return list(self.parents)

            self.select = type("Selection", (), {"parent_selection": staticmethod(choose)})
            before = len(s.candidates)
            try:
                parents, child = super().get_offspring(pop, operator)
                child["uid"] = uid
                if len(s.candidates) == before:
                    s.score(None)
                return parents, child
            finally:
                self.select = original
                self.slot += 1

    evo.InterfaceLLM = Local
    engine.InterfaceEC = Observed
    params = Paras()
    params.set_paras(
        problem=Problem(),
        ec_pop_size=settings["population"],
        ec_m=2,
        ec_n_pop=settings["generations"],
        ec_operators=["e1", "e2", "m1", "m2"],
        exp_n_proc=1,
        exp_output_path=str(work),
        eva_numba_decorator=False,
        eva_timeout=1200 * len(s.instances),
        llm_use_local=True,
        llm_local_url="offline",
    )
    for key in ("pops", "pops_best", "history"):
        (work / "results" / key).mkdir(parents=True, exist_ok=True)
    engine.EOH(params, params.problem, prob_rank, pop_greedy).run()
