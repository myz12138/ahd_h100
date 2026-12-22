"""Exercise durable pair receipts, empty EoH and real BPP evaluation with synthetic completions."""

import csv
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from ahd.contracts import OUTPUT, ROOT, read, save
from ahd.engine.pair import execute
from ahd.plan import key
from ahd.reporting.export import export
from ahd.tasks import seed

(OUTPUT / "runs").mkdir(parents=True, exist_ok=True)
cfg = read(ROOT / "configs/study.json")
infer = cfg["inference"]
calls = []


class Interrupted(Exception):
    pass


def simulated(req):
    if len(calls) == 1 and not interrupted[0]:
        interrupted[0] = True
        raise Interrupted()
    calls.append(req["seed"])
    if method == "reevo":
        code = seed("bpp_offline_aco").replace("_v1", "_v2")
    else:
        code = "def heuristics(demand, capacity):\n    scores=[]\n    return scores"
    answer = "{Test only}\n```python\n" + code + "\n```"
    return dict(response=answer, target=None)


with (
    tempfile.TemporaryDirectory(prefix="test_", dir=OUTPUT / "runs") as tmp,
    patch("ahd.engine.pair.source_lock", return_value={"fixture": "no model"}),
):
    study = Path(tmp).name
    try:
        for method in ["reevo", "eoh"]:
            interrupted = [False]
            calls.clear()
            c = dict(
                read(ROOT / "configs/methods" / (method + ".json")),
                task="bpp_offline_aco",
                method=method,
                seed=2024,
                dataset="optimal_v1",
                group="120",
                model="Qwen3.5-4B",
                take=1,
            )
            c["settings"].update(population=2, initial=2 if method == "reevo" else 4, max_fe=3)
            root = Path(tmp) / key(c)
            save(root / "job.json", dict(config=c, inference=infer))

            def run(*arms, config=c):
                return execute(config, study, 1, infer, ({"fixture": True}, simulated), arms)

            try:
                run("native")
                raise AssertionError("interruption did not fire")
            except Interrupted:
                pass
            run("native")
            n = len(calls)
            assert n == c["settings"]["initial"]
            a = run("enhanced")
            assert a == run("native", "enhanced") and n == len(calls)
            assert a["native"]["initial_sha"] == a["enhanced"]["initial_sha"]
            if method == "eoh":
                assert a["native"]["status"] == a["enhanced"]["status"] == "initialization_failed"
        rows = export(study)
        assert len(rows) == 2 and {r["pair_status"] for r in rows} == {"paired", "no_score"}
        assert next(r for r in rows if r["method"] == "reevo")["delta_pp"] == 0
        out = OUTPUT / "results" / study
        winners = [json.loads(line) for line in (out / "winners.jsonl").read_text().splitlines()]
        children = read(out / "children.json")
        cases = read(out / "instances.json")
        with (out / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
            summary = list(csv.DictReader(f))
        assert len(children) == len(summary) == 7  # 3 ReEvo + 4 EoH, reused by both arms
        assert children.keys() == cases.keys() == {r["id"] for r in summary}
        assert all(r["arm"] == "shared" and not r["parents"] for r in children.values())
        assert len(winners) == 2 and winners[0]["winner_id"] == winners[1]["winner_id"]
        for w in winners:
            cid = w["winner_id"]
            assert children[cid]["code"] == w["code"]
            assert cases[cid][0]["solution"] and cases[cid][0]["gap_pct"] == children[cid]["avg_gap_pct"]
        for cid, child in children.items():
            if child["method"] == "eoh":
                assert child["avg_gap_pct"] is None and cases[cid][0]["status"] != "ok"
        snapshot = {p.name: p.read_bytes() for p in out.iterdir()}
        export(study)
        assert snapshot == {p.name: p.read_bytes() for p in out.iterdir()}
        print("paired resume, shared failures, audit, export passed")
    except BaseException:
        for log in Path(tmp).rglob("*.log"):
            print(log, log.read_text()[-1400:])
        raise
    finally:
        out = OUTPUT / "results" / study
        if out.exists():
            shutil.rmtree(out)
