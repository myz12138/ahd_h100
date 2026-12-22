import json
import math
import os
import signal
import subprocess
import tempfile
import time

from ahd.contracts import OUTPUT, PY, ROOT, SOLVERS, check, digest, encode
from ahd.engine.resources import THREADS, check_contention, usage
from ahd.reporting import gap
from ahd.tasks import module


def evaluate(task, x, code, cpu, timeout=120):
    meta = dict(
        id=x["id"],
        instance_sha=digest(x),
        code_sha=digest(code),
        seed=x["seed"],
        reference=x["reference"],
    )
    with tempfile.TemporaryDirectory(dir=OUTPUT / "runs") as tmp:
        env = dict(
            THREADS,
            PATH="/usr/bin:/bin",
            HOME=tmp,
            AHD_OUTPUT_DIR=str(OUTPUT),
            CUDA_VISIBLE_DEVICES="",
            PYTHONHASHSEED="0",
            PYTHONPATH=str(ROOT / "src"),
            NUMBA_CACHE_DIR=str(OUTPUT / "runs/numba_v2" / task),
            PYTHONNOUSERSITE="1",
        )
        before = usage()
        start = time.monotonic()
        proc = subprocess.Popen(
            ["taskset", "-c", str(cpu), str(PY), "-B", "-m", "ahd.engine.worker"],
            env=env,
            cwd=tmp,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out, err = proc.communicate(
                encode(
                    dict(task=task, instance=x, code=code, cpu=cpu, options=SOLVERS[task]["params"])
                ),
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # The worker exited between the deadline and the signal.
            proc.communicate()
            check_contention(cpu, before, usage(), time.monotonic() - start)
            return dict(meta, status="timeout")
        if proc.returncode:
            if (
                ("ModuleNotFoundError" in err and 'File "candidate"' not in err)
                or (
                    ("Unable to allocate" in err or "MemoryError" in err)
                    and 'File "candidate"' not in err
                )
                or proc.returncode == -9
            ):
                raise RuntimeError("worker environment/resource failure: " + err[-600:])
            status = "candidate_memory" if "MemoryError" in err else "failed"
            return dict(meta, status=status, error=err[-1500:])
        r = json.loads(out)
        if "seconds" in SOLVERS[task]["params"]:
            check_contention(cpu, before, usage(), r["seconds"], r["cpu_seconds"])
        adapter = module(task)
        try:
            actual = adapter.verify_solution(x, r["solution"])
        except ValueError as exc:
            # Treat infeasible candidates like other failed evaluations. A metric
            # mismatch on a feasible solution below remains a hard error.
            return dict(meta, status="invalid_solution", error=str(exc)[:500])
        check(
            math.isfinite(actual) and math.isclose(r["value"], actual, abs_tol=1e-8, rel_tol=0),
            "verification failed",
        )
        return dict(meta, **r, status="ok", gap=gap(actual, x["reference"], task == "mkp_aco"))
