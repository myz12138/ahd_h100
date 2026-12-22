from graphlib import TopologicalSorter

from ahd.contracts import check
from ahd.tasks import JSSP, load


def solve(x, fn, **params):
    result = load(JSSP / "solver.py").solve(x, fn, dict(seed=x["seed"], **params))
    return result["makespan"], result["rows"], result["iterations"]


def verify_solution(x, rows):
    times = x["p"]
    n, m = len(times), len(times[0])
    check(
        len(rows) == m and sorted(u for row in rows for u in row) == list(range(n * m)),
        "operations",
    )
    pred = {i: ([i - 1] if i % m else []) for i in range(n * m)}
    for mac, row in enumerate(rows):
        for i, u in enumerate(row):
            check(x["machine"][u // m][u % m] == mac, "machine assignment")
            if i:
                pred[u].append(row[i - 1])
    finish = {}
    for u in TopologicalSorter(pred).static_order():
        finish[u] = max((finish[v] for v in pred[u]), default=0) + times[u // m][u % m]
    return max(finish.values())
