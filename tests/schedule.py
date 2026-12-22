"""No CUDA. Verify nested concurrency, placement and exact coverage using stub workers."""

import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ahd import cli
from ahd.engine.placement import placement
from ahd.engine.resources import ResourceConflict, check_contention
from ahd.inference.client import Allocation, BackendError
from ahd.plan import build, key

args = SimpleNamespace(
    config=Path("configs/study.json"),
    study="test",
    models=None,
    tasks="bpp_offline_aco",
    methods=None,
    groups=None,
    gpus="0,1",
    arm="both",
    wait=False,
    command="run",
)
name, jobs, inf, par = build(args)
running = {}
loaded = []
solvers = set()
seen = set()
lock = Lock()
live = 0
peak = 0


@contextmanager
def resident(size, cards, chunk, *, allocation, core):
    with lock:
        assert allocation == cards
        k = (cards[0], size)
        assert k not in running and core not in running.values()
        if not getattr(args, "share_gpu", False):
            assert all(other[0] != cards[0] for other in running)
        loaded.append(k)
        assert len(cards) == cli.PROFILES[size]["gpus"]
        running[k] = core
    try:
        yield size, lambda req: None
    finally:
        with lock:
            del running[k]


def execute(c, study, lanes, inference, service, arms):
    global live, peak
    with lock:
        assert service[0] == c["model"] and key(c) not in seen and arms == ("native", "enhanced")
        if getattr(args, "batches", None):
            assert study == f"h100_v1_{c['model']}_{c['method']}_test"
        assert lanes and solvers.isdisjoint(lanes) and set(running.values()).isdisjoint(lanes)
        assert len(lanes) == len(set(lanes))
        solvers.update(lanes)
        seen.add(key(c))
        live += 1
        peak = max(peak, live)
    time.sleep(0.02)
    with lock:
        solvers.difference_update(lanes)
        live -= 1


with (
    TemporaryDirectory() as tmp,
    patch.multiple(
        cli,
        OUTPUT=Path(tmp),
        control_affinity=lambda cpus: nullcontext(),
        gpu_lease=lambda cards, sizes: nullcontext(cards),
        worker=resident,
        physical_cores=lambda width, timeout: nullcontext(list(range(min(width, capacity)))),
        execute=execute,
        pressure=lambda: (100 * 2**30, 0, 0),
        inventory=lambda: {i: dict(free=90000, total=90000, pids=set(), busy=0, uid=i) for i in "01"},
        permitted=lambda *_: None,
        export=lambda *_: None,
        assets=lambda *_: None,
        source_lock=lambda *_: None,
    ),
):
    capacity = 32
    with patch.object(cli, "inventory", return_value={i: dict(total=4096) for i in "01"}):
        args.wait = True
        try:
            cli.launch(args, name, jobs, inf, par)
        except ValueError as exc:
            assert "总容量" in str(exc)
        else:
            raise AssertionError("impossible GPU allocation")
        args.wait = False
    cli.launch(args, name, jobs, inf, par)
    assert not running and len(seen) == len(jobs) == 72 and 2 <= peak <= 4
    print("scheduler passed", len(seen), peak)

    capacity = 2
    peak = 0
    seen.clear()
    cli.launch(args, name, jobs[:6], inf, par)
    assert peak == 1 and len(seen) == 6
    capacity = 1
    try:
        cli.launch(args, name, jobs[:1], inf, par)
    except RuntimeError as exc:
        assert "No safe" in str(exc)
    else:
        raise AssertionError("failed to reserve CPU for solver")
    print("small CPU allocation passed")

    args.share_gpu = True
    args.study = None
    args.batches = "Llama3.2-1B/reevo,Qwen3-14B/reevo,Qwen3.5-4B/reevo,Qwen3.5-9B/eoh,Qwen3.5-4B/hercules,Qwen3.5-2B/reevo"
    args.tag = "test"
    args.gpus = "0"
    names, group, inf, par = cli.batch_plan(args)
    assert len(group) == 18 and len(names) == 6
    for capacity, cap, expected in ((32, 3, 3), (32, 2, 2), (4, 3, 2), (2, 3, 1)):
        args.max_models_per_gpu = cap
        loaded.clear()
        seen.clear()
        peak = 0
        with patch.object(
            cli, "gpu_lease", side_effect=lambda cards, sizes: nullcontext(cards)
        ) as leases:
            cli.launch(args, names, group, inf, par)
            assert max(len(c.args[1]) for c in leases.call_args_list) == expected
        assert len(seen) == 18 and len(loaded) == 5 and not solvers and not running
        assert all(gpu == "0" for gpu, _ in loaded)
        assert loaded[-2][1] == "Qwen3-14B"
        assert loaded[-1][1] == "Llama3.2-1B"
        assert leases.call_args_list[-1].args[1] == ["Llama3.2-1B"]
    print("shared exact coverage, per-batch names, limits, CPU isolation passed")
    args.batches = "Qwen3.5-4B/reevo,Qwen3.5-4B/reevo"
    try:
        cli.batch_plan(args)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate combination")

counts = {"Llama3.2-1B": 3, "Qwen3.5-4B": 3, "Qwen3.5-9B": 3}
table = {i: dict(free=80000, busy=0, pids=set(), uid=i) for i in "01"}
assert placement(["0"], table, counts, 3, 3) == {"0": ["Qwen3.5-9B", "Qwen3.5-4B", "Llama3.2-1B"]}
assert len(placement(["0", "1"], table, counts, 3, 3)) == 2
table["0"]["free"] = 41000
assert placement(["0"], table, counts, 3, 3) == {"0": ["Qwen3.5-9B", "Llama3.2-1B"]}
assert placement(["0"], table, counts, 0, 3) == {}
table["0"]["pids"] = {42, 43}
assert "0" not in placement(["0", "1"], table, counts, 3, 3)
alloc = Allocation(["0"], table)
for pid in (42, 43):
    child = Mock(pid=pid)
    child.poll.return_value = None
    alloc.members[child] = "model"
alloc.validate(table)
for foreign in (True, False):
    if foreign:
        table["0"]["pids"].add(44)
    else:
        table["0"]["pids"].remove(44)
        child.poll.return_value = 1
    try:
        alloc.validate(table)
    except BackendError:
        pass
    else:
        raise AssertionError("foreign or exited PID was allowed")
with patch("ahd.engine.resources.siblings", return_value=("0,4", (0, 4))):
    check_contention(0, {4: (0, 0)}, {4: (95, 100)}, 10, 9.8)
    for idle, cpu_time in ((80, 10), (99, 7)):
        try:
            check_contention(0, {4: (0, 0)}, {4: (idle, 100)}, 10, cpu_time)
        except ResourceConflict:
            pass
        else:
            raise AssertionError("missed CPU interference")
print("placement, VRAM reserves, foreign PID and CPU interference passed")
