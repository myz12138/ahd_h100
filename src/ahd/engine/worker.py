"""Run a single local research candidate. Resource limits are not a security sandbox."""

import ast
import contextlib
import json
import os
import random
import resource
import sys
import time

from ahd.contracts import check, encode
from ahd.engine.resources import THREADS
from ahd.tasks import module


def function(task, code):

    name = {"fssp_gls": "get_matrix_and_jobs", "jssp_gls": "get_matrix_and_operations"}.get(
        task, "heuristics"
    )
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            for lib in (
                [node.module] if isinstance(node, ast.ImportFrom) else [v.name for v in node.names]
            ):
                check(
                    lib
                    and lib.split(".")[0]
                    in {
                        "numpy",
                        "math",
                        "random",
                        "itertools",
                        "collections",
                        "typing",
                        "scipy",
                        "statistics",
                        "functools",
                        "heapq",
                        "bisect",
                        "operator",
                        "copy",
                        "numba",
                    },
                    "unsupported import",
                )
        if isinstance(node, ast.Name):
            check(
                node.id
                not in {
                    "open",
                    "exec",
                    "eval",
                    "compile",
                    "globals",
                    "locals",
                    "__import__",
                    "input",
                    "breakpoint",
                },
                "restricted name",
            )
        if isinstance(node, ast.Attribute):
            check(not node.attr.startswith("__"), "restricted attribute")
    if task == "vrptw_lns":
        return code
    scope = {"__name__": "candidate"}
    exec(compile(tree, "candidate", "exec"), scope)
    matches = [scope[name + s] for s in ("", "_v1", "_v2", "_v3") if callable(scope.get(name + s))]
    check(len(matches) == 1, "expected exactly one task entry point")
    return matches[0]


def run(request):
    cpu = request["cpu"]
    check(os.sched_getaffinity(0) == {cpu}, "worker affinity")
    check(all(os.environ[k] == "1" for k in THREADS), "thread settings")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))
    import numpy as np

    task, x = request["task"], request["instance"]
    random.seed(x["seed"])
    np.random.seed(x["seed"])
    if task in ("mkp_aco", "cvrp_aco") or "torch" in request["code"]:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(x["seed"])
    if task == "mkp_aco":
        original = np.random.default_rng
        np.random.default_rng = lambda seed=None: original(x["seed"] if seed is None else seed)
    adapter = module(task)

    def used():
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        return time.process_time() + children.ru_utime + children.ru_stime

    cpu_start = used()
    start = time.monotonic()
    options = request["options"]
    value, solution, iterations = adapter.solve(x, function(task, request["code"]), **options)
    check(os.sched_getaffinity(0) == {cpu}, "affinity changed")
    return dict(
        value=value,
        solution=solution,
        iterations=iterations,
        seconds=time.monotonic() - start,
        cpu_seconds=used() - cpu_start,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cpu=cpu,
    )


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        result = run(json.load(sys.stdin))
    print(encode(result))
