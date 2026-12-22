import math

from ahd.contracts import check


def distance(routes, x):
    demands, points = x["demands"], x["coords"]
    check(
        sorted(i for route in routes for i in route) == list(range(1, len(demands))),
        "invalid coverage",
    )
    check(all(sum(demands[i] for i in route) <= x["capacity"] for route in routes), "invalid load")
    return sum(
        int(math.dist(points[i], points[j]) + 0.5)
        for route in routes
        for i, j in zip([0] + route, route + [0])
    )


def solve(x, fn, **params):
    from .solve import solve as run

    return run(x, fn, **params)


def verify_solution(x, routes):
    return distance(routes, x)
