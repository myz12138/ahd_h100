import math

from ahd.contracts import SOLVERS, check
from ahd.tasks import VRP, load


def solve(x, code, **limits):
    limits = SOLVERS["vrptw_lns"]["params"] | limits
    r = load(VRP / "core.py").solve(x, code, **limits)
    check(r["status"] == "OK", "no valid repair")
    return r["objective"], r["routes"], r["rounds"]


def verify_solution(x, routes):
    nodes = x["nodes"]
    check(len(routes) <= x["fleet"], "fleet")
    check(sorted(v for r in routes for v in r[1:-1]) == list(range(1, len(nodes))), "coverage")
    total = 0
    for route in routes:
        check(len(route) > 2 and route[0] == route[-1] == 0, "depot")
        time = load = 0
        for u, v in zip(route, route[1:]):
            a, b = nodes[u], nodes[v]
            dist = math.isqrt(100 * ((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))
            total += dist
            load += b[3]
            time = max(time + dist, 10 * b[4])
            check(time <= 10 * b[5] and load <= x["capacity"], "infeasible route")
            time += 10 * b[6]
    return total / 10
