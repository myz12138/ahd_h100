from ahd.contracts import check
from ahd.tasks import MKP, load


def solve(x, fn, *, ants, iterations):
    import numpy as np
    import torch

    aco = load(MKP / "vendor/reevo/problems/mkp_aco/aco.py")
    p = np.asarray(x["prize"], dtype=np.float64)
    w = np.asarray(x["weights"], dtype=np.float64).T.copy() / np.asarray(x["capacity"])
    h = fn(p.copy(), w.copy())
    check(
        h.shape == p.shape and h.dtype.kind in "fiu" and np.isfinite(h).all(), "invalid item scores"
    )
    h = h + 1e-9
    h[h < 1e-9] = 1e-9
    torch.manual_seed(x["seed"])
    value, sol = aco.ACO(*map(torch.from_numpy, [p, w, h]), ants).run(iterations)
    return int(value.item()), sol[sol != len(p)].tolist(), iterations


def verify_solution(x, ids):
    check(
        len(set(ids)) == len(ids) and all(type(i) is int and 0 <= i < x["n"] for i in ids),
        "invalid items",
    )
    for w, q in zip(x["weights"], x["capacity"], strict=True):
        check(sum(w[i] for i in ids) <= q, "capacity exceeded")
    return sum(x["prize"][i] for i in ids)
