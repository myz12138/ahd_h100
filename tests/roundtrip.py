"""Exercise durable pair receipts, frozen initialization and real BPP evaluation."""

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
from ahd.methods.initial import load_initial

(OUTPUT / "runs").mkdir(parents=True, exist_ok=True)
cfg = read(ROOT / "configs/study.json")
infer = cfg["inference"]

def simulated(req):
    raise AssertionError("initialization requested an LLM")


with (
    tempfile.TemporaryDirectory(prefix="test_", dir=OUTPUT / "runs") as tmp,
    patch("ahd.engine.pair.source_lock", return_value={"fixture": "no model"}),
):
    study = Path(tmp).name
    try:
        for method in ["reevo", "eoh"]:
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
            c["budget"] = 1  # No complete evolution batch fits.
            for arm in c["arm_limits"].values():
                arm["budget"] = 1
            root = Path(tmp) / key(c)
            save(root / "job.json", dict(config=c, inference=infer))

            def run(*arms, config=c):
                return execute(config, study, 1, infer, ({"fixture": True}, simulated), arms)

            run("native")
            # Simulate an interruption after the last shared evaluation.
            (root / "native/summary.json").unlink()
            run("native")
            a = run("enhanced")
            assert a == run("native", "enhanced")
            assert a["native"]["initial_sha"] == a["enhanced"]["initial_sha"]
            for arm in a.values():
                assert arm["calls"] == arm["initial_generations"] == 0
                assert arm["initial_evaluations"] == 8 + int(method == "reevo")
        rows = export(study)
        assert len(rows) == 2 and {r["pair_status"] for r in rows} == {"paired"}
        assert next(r for r in rows if r["method"] == "reevo")["delta_pp"] == 0
        out = OUTPUT / "results" / study
        winners = [json.loads(line) for line in (out / "winners.jsonl").read_text().splitlines()]
        children = read(out / "children.json")
        cases = read(out / "instances.json")
        with (out / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
            summary = list(csv.DictReader(f))
        assert len(children) == len(summary) == 17  # seed + two banks of eight, reused by both arms
        assert children.keys() == cases.keys() == {r["id"] for r in summary}
        assert all(r["arm"] == "shared" and not r["parents"] for r in children.values())
        assert len(winners) == 4 and len({w["winner_id"] for w in winners}) == 2
        for w in winners:
            cid = w["winner_id"]
            assert children[cid]["code"] == w["code"]
            assert cases[cid][0]["solution"] and cases[cid][0]["gap_pct"] == children[cid]["avg_gap_pct"]
        expected = {r["code"] for r in load_initial("bpp_offline_aco", 8)}
        for m in ("reevo", "eoh"):
            assert expected <= {r["code"] for r in children.values() if r["method"] == m}
        snapshot = {p.name: p.read_bytes() for p in out.iterdir()}
        export(study)
        assert snapshot == {p.name: p.read_bytes() for p in out.iterdir()}
        print("paired resume, frozen initialization, audit, export passed")
    except BaseException:
        for log in Path(tmp).rglob("*.log"):
            print(log, log.read_text()[-1400:])
        raise
    finally:
        out = OUTPUT / "results" / study
        if out.exists():
            shutil.rmtree(out)
