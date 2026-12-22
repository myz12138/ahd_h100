import os
import statistics
from contextlib import nullcontext
from dataclasses import asdict

from ahd.contracts import SOLVERS, check, digest, save
from ahd.engine import Ledger, ReplayError
from ahd.engine.evaluate import evaluate
from ahd.engine.resources import ResourceConflict, physical_cores, pressure, siblings


class Session:
    def __init__(self, spec, folder, instances, backend, enhanced, *, limit=None):
        self.spec, self.folder, self.instances, self.backend = spec, folder, instances, backend
        check(digest(instances) == spec.dataset_sha, "unfrozen data")
        self.policy = spec.policy
        self.expanded = enhanced and self.policy.branches > 1
        self.limit = spec.budget if limit is None else limit
        check(0 < self.limit <= spec.budget, "arm budget outside pair ceiling")
        self.ledger = Ledger(folder / "events", self.limit, spec.fingerprint())
        self.shared = Ledger(folder.parent / "shared", 0, spec.fingerprint())
        self.enhanced = enhanced
        self.history, self.records, self.pairs = [], [], []
        self.rejected = 0
        self.initializing = True
        self.contexts = {}
        self.candidates = []
        self.active = None
        self.target = None
        self.cycle = 0
        self.completed_generations = 0
        self.generated_ids = []
        self.identity = None

    @property
    def spent(self):
        return self.ledger.count

    def event(self, phase, payload, execute):
        ledger = self.shared if self.initializing else self.ledger
        if self.initializing and self.enhanced:
            check(
                (ledger.path / f"{ledger.index:06d}.json").exists(), "missing shared initialization"
            )
        return ledger.event(phase, payload, execute)

    def issue(
        self, messages, op, phase, temperature=1.0, spans=(), context=None, branch=None, parents=()
    ):
        if self.initializing:
            phase = "initial"
        if not self.expanded or phase != "generation":
            branch = None
        if branch is not None:
            check(context is not None and context != "", "missing context")
            prompt = digest([messages, parents])
            check(
                self.contexts.setdefault(context, prompt) == prompt,
                "different prompts in one context",
            )
        seed = int(
            digest([self.spec.seed, phase, self.shared.index if self.initializing else self.spent])[
                :8
            ],
            16,
        )
        req = dict(
            messages=messages,
            op=op,
            seed=seed,
            temperature=temperature,
            max_tokens=int(os.environ.get("AHD_MAX_TOKENS", "2048")),
            policy=asdict(self.policy),
            context=context,
            branch=branch,
            parents=parents,
            focus_seed=int(digest([self.spec.seed, context])[:8], 16),
            spans=[asdict(s) for s in spans],
        )
        result = self.event(phase, req, lambda: self.backend(req))
        if phase == "generation":
            if self.spec.method in ("eoh", "refineevo"):
                self.generated_ids.clear()  # native parser retries supersede this slot
            self.generated_ids.append(self.spent)
        self.records.append(
            dict(
                op=op,
                phase=phase,
                calls=self.spent,
                context=context,
                branch=branch,
                target=result.get("target"),
                parents=parents,
                request=digest(req),
            )
        )
        return result["response"]

    def complete(self, owner, op, batch, temp):
        self.initializing = op == "init_population"
        result = []
        k = self.policy.branches if self.expanded else 1
        for j, msg in enumerate(batch):
            if op in ("crossover", "mutate"):
                parents = self.pairs[j // k] if op == "crossover" else [owner.elitist["uid"]]
                context = f"{owner.iteration}/{op}/{j // k}"
                spans = msg[1]["content"].spans
                result.append(
                    self.issue(msg, op, "generation", temp, spans, context, j % k, parents)
                )
            else:
                phase = "reflection" if "reflection" in op else "direction"
                result.append(self.issue(msg, op, phase, temp))
        return result

    def identify(self, uid, generation, operator):
        """Set the native identity before scoring, including failed parser slots."""
        self.identity = dict(uid=uid, generation=generation, operator=operator)

    def score(self, code):
        call = 0 if self.initializing else (
            self.generated_ids.pop(0) if self.generated_ids else None
        )
        identity, self.identity = self.identity, None
        if identity is None or (call is None and code):
            raise ReplayError("missing candidate identity")
        meta = dict(
            code=code, call=self.spent, generation_call=call, dataset=self.spec.dataset_sha,
            **identity,
        )

        def run():
            if not code:
                return dict(status="parse_failure", instances=[])
            return score_cases(
                self.spec.task, self.instances, code, int(os.environ.get("AHD_LANES", "1"))
            )

        try:
            result = self.event("evaluation", meta, run)
        except Exception as exc:
            # Upstream catches Exception around score(). An uncommitted
            # environment error must abort the pair before any further LLM call.
            raise ReplayError("evaluation did not commit: " + str(exc)) from exc
        self.candidates.append(
            dict(
                call=self.spent,
                generation_call=call,
                initial=self.initializing,
                code_sha=digest(code),
                index=len(self.candidates),
                **identity,
                **result,
            )
        )
        return float(result["objective"]) if result["status"] == "ok" else None

    def evaluate(self, item, iteration):
        self.initializing = iteration < 2
        op = ("seed", "init_population")[iteration] if self.initializing else (
            "mutate" if iteration % 2 else "crossover"
        )
        self.identify(item["uid"], iteration // 2, op)
        return self.score(item["code"])

    def selected(self, pairs, it):
        self.initializing = False
        self.pairs = pairs
        self.records.append(dict(selection=it, parents=pairs, rejections=self.rejected))

    def updated(self, row):
        self.records.append(dict(update=row))
        # Seed and initial population are updates 1 and 2. Then each pair of
        # updates completes crossover and mutation.
        if (
            self.spec.method in ("reevo", "hercules")
            and row["iteration"] > 2
            and row["iteration"] % 2 == 0
        ):
            self.completed_generations += 1

    def finish(self, status):
        valid = [r for r in self.candidates if r["status"] == "ok"]
        summary = dict(
            status=status,
            calls=self.spent,
            completed_generations=self.completed_generations,
            shared_events=self.shared.index,
            evaluations=len(self.candidates),
            failures=len(self.candidates) - len(valid),
            best=min(valid, key=lambda r: r["objective"]) if valid else None,
        )
        save(self.folder / "trace.json", self.records)
        save(self.folder / "candidates.json", self.candidates)
        save(self.folder / "summary.json", summary)
        return summary


def score_cases(task, instances, code, width):
    """Retain all dispatched cases. The first failure in frozen order decides status."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    queue_lock = Lock()
    pending = iter(enumerate(instances))
    results = [None] * len(instances)
    stop = False

    def solve_lane(cpu):
        nonlocal stop
        while True:
            with queue_lock:
                item = None if stop else next(pending, None)
            if item is None:
                return
            i, x = item
            results[i] = evaluate(task, x, code, cpu, timeout=SOLVERS[task]["timeout"])
            if results[i]["status"] != "ok":
                with queue_lock:
                    stop = True
                return

    reserved = os.environ.get("AHD_RESERVED_CPUS")
    if reserved:
        # Only drive() provides this variable to the fresh pair process.
        assigned = tuple(map(int, reserved.split(",")))
        labels = {siblings(cpu)[0] for cpu in assigned}
        check(
            len(assigned) == len(labels) == width
            and labels.isdisjoint(siblings(c)[0] for c in os.sched_getaffinity(0)),
            "overlapping solver or controller cores",
        )
        mem, psi, _ = pressure()
        if mem < 4 * 2**30 or psi > 1:
            raise ResourceConflict("host memory pressure before evaluation")
        lease = nullcontext(assigned[: len(instances)])
    else:
        lease = physical_cores(min(width, len(instances)))
    with lease as cpus, ThreadPoolExecutor(len(cpus)) as pool:
        list(pool.map(solve_lane, cpus))
    # Dispatch is ordered, but concurrent lanes can finish later cases before
    # the failure becomes visible. Keep those receipts without scoring the group.
    for answer in results:
        if answer["status"] != "ok":
            return dict(status=answer["status"], instances=[r for r in results if r is not None])
    return dict(
        status="ok",
        instances=results,
        objective=(-1 if task == "mkp_aco" else 1) * statistics.mean(a["value"] for a in results),
        gap=statistics.mean(a["gap"] for a in results),
    )
