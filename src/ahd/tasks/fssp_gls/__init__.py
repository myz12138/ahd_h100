"""Run the archived official EoH GLS loop, observing its incumbent on return."""

import sys
from types import SimpleNamespace

from ahd.contracts import SOLVERS, check
from ahd.tasks import FSSP_SUPPORT

_DEFAULTS = SOLVERS["fssp_gls"]["params"]


def solve(x, fn, *, iterations=_DEFAULTS["iterations"], seconds=_DEFAULTS["seconds"]):
    import random

    import numpy as np
    from numba import njit

    sys.path.insert(0, str(FSSP_SUPPORT / "official"))
    import prob as gls

    for func in (gls.makespan, gls.local_search, gls.local_search_perturb):
        func.enable_caching()

    @njit
    def set_seed(s):
        np.random.seed(s)

    obj = object.__new__(gls.JSSPGLS)
    obj.n_inst_eva = 1
    obj.iter_max = iterations
    obj.time_max = seconds
    obj.tasks_val = [x["n"]]
    obj.machines_val = [x["m"]]
    obj.tasks = [np.array(x["matrix"], float)]
    record = {}

    def observe(frame, event, value):
        if event != "return":
            return
        if frame.f_code is gls.JSSPGLS.neh.__code__:
            check(
                list(value[0]) == x["initial_NEH_sequence"]
                and value[1] == x["initial_NEH_makespan"],
                "NEH drift",
            )
            record["init"] = True
        if frame.f_code is gls.JSSPGLS.gls.__code__:
            record.update(frame.f_locals)

    random.seed(2024)
    np.random.seed(2024)
    set_seed(2024)
    sys.setprofile(observe)
    try:
        value = obj.gls(SimpleNamespace(get_matrix_and_jobs=fn))
    finally:
        sys.setprofile(None)
    check(
        record.get("init") and 0 < record.get("n_itr", 0) <= iterations and value < 1e10,
        "incomplete GLS",
    )
    return float(value), list(map(int, record["pi_best"])), record["n_itr"]


def verify_solution(x, order):
    check(sorted(order) == list(range(x["n"])), "job permutation")
    finish = [0] * (x["m"] + 1)
    for j in order:
        for k, d in enumerate(x["matrix"][j], 1):
            finish[k] = max(finish[k], finish[k - 1]) + d
    return finish[-1]
