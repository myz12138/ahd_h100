import statistics

from ahd.contracts import check


def gap(value, reference, maximize=False):
    check(reference > 0, "missing positive reference")
    return 100 * (value / reference - 1) * (-1 if maximize else 1)


def compare(rows, seeds):
    index = {(r["seed"], r["arm"]): r for r in rows}
    check(
        len(rows) == len(index)
        and set(index) == {(s, a) for s in seeds for a in ("native", "enhanced")},
        "incomplete pairs",
    )
    for seed in seeds:
        a, b = [index[seed, arm] for arm in ("native", "enhanced")]
        for k in ("calls", "task", "model", "method", "dataset_sha", "init_sha"):
            check(a[k] == b[k], f"pair differs: {k}")
    base, boost = [
        statistics.mean(index[s, a]["gap"] for s in seeds) for a in ("native", "enhanced")
    ]
    return dict(native=base, enhanced=boost, delta_pp=boost - base)
