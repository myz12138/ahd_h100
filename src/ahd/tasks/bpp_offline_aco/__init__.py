from ahd.contracts import check
from ahd.tasks import UP, load


def solve(x, fn, *, ants, iterations):
    import random

    import numpy as np

    aco = load(UP / "reevo/problems/bpp_offline_aco/aco.py")
    demand = np.array(x["weights"], dtype=int)
    h = fn(demand.copy(), x["capacity"])
    check(
        h.shape == (len(demand),) * 2 and np.isfinite(h).all() and h.max() > 0, "invalid BPP matrix"
    )
    random.seed(x["seed"])
    np.random.seed(x["seed"])
    aco.uniform_generator = aco.uniform_number_generator()
    cost, path = aco.ACO(
        demand, h.astype(float), capacity=x["capacity"], n_ants=ants, greedy=False
    ).run(iterations)
    return int(cost), aco.organize_path(path)[1].tolist(), iterations


def verify_solution(x, assignment):
    bins = {}
    for item, b in zip(x["weights"], assignment, strict=True):
        check(type(b) is int and b >= 0, "invalid bin")
        bins[b] = bins.get(b, 0) + item
    check(max(bins.values()) <= x["capacity"], "overload")
    return len(bins)
