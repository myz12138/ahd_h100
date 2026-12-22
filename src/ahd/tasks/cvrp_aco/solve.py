import numpy as np
import torch
from scipy.spatial import distance_matrix

from ahd.contracts import check
from ahd.tasks import UP, load


def solve(x, fn, *, ants, iterations):
    aco = load(UP / "reevo/problems/cvrp_aco/aco.py")
    xy = np.array(x["coords"], np.float64)
    d = np.array(x["demands"], np.float64)
    mat = np.floor(distance_matrix(xy, xy) + 0.5)
    h = mat.copy()
    h[h == 0] = 1
    heu = fn(h, xy.copy(), d.copy(), x["capacity"]) + 1e-9
    check(heu.shape == mat.shape and np.isfinite(heu).all(), "invalid edge matrix")
    heu[heu < 1e-9] = 1e-9
    engine = aco.ACO(mat, d, heu, x["capacity"], n_ants=ants, device="cpu")
    torch.manual_seed(x["seed"])
    value = float(engine.run(iterations))
    tour = engine.shortest_path.tolist()
    check(tour[0] == tour[-1] == 0, "invalid depot")
    routes = []
    cur = []
    for node in tour:
        if node:
            cur.append(node)
        elif cur:
            routes.append(cur)
            cur = []
    return value, routes, iterations
