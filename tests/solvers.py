"""Run one official seed from each group at production solver limits. No LLM."""

from ahd.contracts import OUTPUT, ROOT, check, read
from ahd.engine.session import score_cases
from ahd.tasks import JSSP, inputs, load, seed

(OUTPUT / "runs").mkdir(parents=True, exist_ok=True)
for task, t in read(ROOT / "data/catalog.json").items():
    cases = [next(inputs(task, g)) for g in t["groups"]]
    if task == "jssp_gls":
        orb = next(x for x in inputs(task, "10") if x["id"] == "orb07")
        check(orb["p"][-1][-1] == 0, "orb07 zero-duration operation changed")
        cases.append(orb)
        decode = load(JSSP / "solver.py").decode
        check(decode([[0, 2], [1, 3]], [0, 2, 3, 1], 2)[0] == 4, "zero finish skipped")
    r = score_cases(task, cases, seed(task), 3)
    if r["status"] != "ok":
        failed = next(x for x in r["instances"] if x["status"] != "ok")
        raise RuntimeError(f"{task}/{failed['id']} {str(failed)[-1200:]}")
    print(
        task, [(x["id"], x["value"], x["iterations"], x["cpu"]) for x in r["instances"]], flush=True
    )
