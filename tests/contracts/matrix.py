import itertools
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ahd.contracts import OUTPUT, PY, ROOT, save
from ahd.engine.resources import THREADS, physical_cores
from ahd.tasks import TASKS


def test(args, cpu):
    task, method = args
    p = dest / task / method
    p.mkdir(parents=True, exist_ok=True)
    for arm in ("native", "enhanced"):
        with (p / (arm + ".log")).open("w") as log:
            proc = subprocess.run(
                [
                    "taskset",
                    "-c",
                    str(cpu),
                    str(PY),
                    str(ROOT / "tests/contracts/fixture.py"),
                    str(p),
                    task,
                    method,
                    arm,
                    str(k),
                ],
                stdout=log,
                stderr=log,
                env=dict(
                    THREADS,
                    PATH="/usr/bin:/bin",
                    PYTHONPATH=str(ROOT / "src"),
                    PYTHONDONTWRITEBYTECODE="1",
                    HF_HUB_OFFLINE="1",
                    PYTHONHASHSEED="0",
                ),
                timeout=180,
            )
        if proc.returncode:
            print("FAIL", task, method, arm, flush=True)
            return False
    print("ok", task, method, flush=True)
    return True


if __name__ == "__main__":
    k = int(sys.argv[1])
    (OUTPUT / "runs").mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix=f"contracts{k}-", dir=OUTPUT / "runs"))
    print(dest, flush=True)
    cases = list(
        itertools.product(
            TASKS if len(sys.argv) < 3 else sys.argv[2:], ["reevo", "hercules", "eoh", "refineevo"]
        )
    )
    with physical_cores(3) as cpus, ThreadPoolExecutor(len(cpus)) as pool:

        def lane(i):
            return [test(pair, cpus[i]) for pair in cases[i :: len(cpus)]]

        pieces = list(pool.map(lane, range(len(cpus))))
        results = [pieces[j % len(cpus)][j // len(cpus)] for j in range(len(cases))]
    save(dest / "status.json", {"/".join(pair): ok for pair, ok in zip(cases, results)})
    if not all(results):
        sys.exit(1)
