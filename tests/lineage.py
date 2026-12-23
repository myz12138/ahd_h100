"""Offline regression for retries, duplicate text, partial failures and shared roots."""

from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from threading import Event
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ahd.contracts import Policy, RunSpec, digest, read, save
from ahd.engine.session import Session
from ahd.reporting import gap
from ahd.reporting.audit import events, verify_arm
from ahd.reporting.lineage import Archive

cases = [dict(id=str(i), reference=10) for i in range(3)]
spec = RunSpec("mkp_aco", "refineevo", "Qwen3.5-4B", 2024, 20, Policy(5, strength=2.0, groups=1), digest(cases), "test")
cfg = dict(vars(spec), group="20-30")
code = "def heuristics(): return 1"
valid = [dict(**x, status="ok", value=9, gap=10, solution=[1]) for x in cases]
ok = dict(status="ok", objective=-9, gap=10, instances=valid)
failed = dict(status="timeout", instances=[valid[0], dict(**cases[1], status="timeout")])


def simulated(req):
    return dict(response=code, target="task" if req["branch"] is not None else None)


with TemporaryDirectory() as folder:
    archive = Archive()
    for arm in ("native", "enhanced"):
        root = Path(folder) / arm
        s = Session(spec, root, cases, simulated, arm == "enhanced")
        replies = [ok, failed] if s.enhanced else [ok, ok, ok, failed]
        with patch("ahd.engine.session.score_cases", side_effect=replies) as solve:
            for uid in (1, 2):
                s.identify(uid, 0, "init")
                s.score(code)
            s.initializing = False
            # The first response is superseded. The actual parent is UID 2.
            s.issue([], "op3", "generation", context="old", branch=1, parents=[1])
            s.issue([], "op3", "generation", context="final", branch=1, parents=[2])
            s.identify(4, 1, "op3")
            s.score(code)
            s.issue([], "op1", "generation", context="pair", branch=1, parents=[4, 1])
            s.identify(5, 2, "op1")
            s.score(code)
            s.issue([], "op4", "generation", context="empty", branch=1, parents=[4])
            s.identify(6, 2, "op4")
            s.score(None)
        assert solve.call_count == len(replies)
        s.finish("native_end")
        history = list(events(root.parent / "shared")) + list(events(root / "events"))
        a, b, child, timeout, empty = archive.add(cfg, arm, cases, history)
        data = archive.children
        assert a != b and data[a]["code_sha"] == data[b]["code_sha"] == data[child]["code_sha"]
        assert data[child]["parents"] == [b] and data[child]["generation_call"] == 2
        assert data[child]["avg_objective"] == 9 and data[child]["avg_gap_pct"] == 10
        assert data[child]["factor"] == (2 if arm == "enhanced" else 1)
        assert data[timeout]["parents"] == [child, a] and data[timeout]["avg_gap_pct"] is None
        assert [r["status"] for r in archive.instances[timeout]] == ["ok", "timeout", "not_scored"]
        assert data[empty]["parents"] == [child] and data[empty]["status"] == "parse_failure"
        assert all(r["status"] == "not_scored" for r in archive.instances[empty])
        assert read(root / "summary.json")["failures"] == 2
    assert len(archive.children) == len(archive.summary) == len(archive.instances) == 8
print("lineage: shared roots, retries, duplicate code, failed slots and MKP signs passed")


def parallel_failure():
    """One in-flight success must survive a timeout on the first case."""
    data = [
        dict(id=i, reference=10, seed=42, n=1, prize=[9], weights=[[1]], capacity=[1])
        for i in range(2)
    ]
    finished = Event()
    running = Event()

    def evaluate(task, x, source, cpu, timeout):
        receipt = dict(id=x["id"], seed=x["seed"], reference=x["reference"],
                       instance_sha=digest(x), code_sha=digest(source))
        if x["id"] == 0:
            assert running.wait(5)
            finished.set()
            return dict(receipt, status="timeout")
        running.set()
        assert finished.wait(5)
        return dict(receipt, status="ok", solution=[0], gap=gap(9, 10, True), value=9)

    with TemporaryDirectory() as folder:
        root = Path(folder)
        local = RunSpec(**{**vars(spec), "dataset_sha": digest(data)})
        save(root / "run.json", dict(spec=asdict(local)))
        save(root / "instances.json", data)
        s = Session(local, root / "native", data, simulated, False)
        s.identify(1, 0, "init")
        with (
            patch.dict("os.environ", AHD_LANES="2", AHD_RESERVED_CPUS=""),
            patch("ahd.engine.session.physical_cores", return_value=nullcontext([0, 1])),
            patch("ahd.engine.session.evaluate", side_effect=evaluate),
        ):
            assert s.score(code) is None
        assert s.finish("initialization_failed")["best"] is None
        verify_arm(root, "native")
        history = list(events(root / "shared"))
        archive = Archive()
        (cid,) = archive.add(cfg, "native", data, history)
        rows = archive.instances[cid]
        assert rows[0]["status"] == "timeout" and rows[1]["solution"] == [0]
        assert archive.children[cid]["avg_gap_pct"] is None
        # Even a self-consistent stored hash must not hide an invalid solution.
        record = history[0]
        record["result"]["instances"][1]["solution"] = []
        record["sha"] = digest(record["result"])
        save(root / "shared/000000.json", record)
        s.candidates[0]["instances"][1]["solution"] = []
        save(root / "native/candidates.json", s.candidates)
        try:
            verify_arm(root, "native")
        except ValueError as exc:
            assert str(exc) == "invalid objective"
        else:
            raise AssertionError("failed candidate escaped solution audit")


parallel_failure()
print("parallel failure receipts and independent verification passed")
