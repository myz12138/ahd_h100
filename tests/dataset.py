"""Verify the frozen six-task release without starting any solver or model."""

import csv
from types import SimpleNamespace

from ahd.contracts import ROOT, SOLVERS, check, read
from ahd.plan import build
from ahd.tasks import TASKS, inputs

data = ROOT / "data"
config = ROOT / "configs/study.json"
catalog = read(data / "catalog.json")
groups = read(config)["groups"]
check(
    set(TASKS) == set(groups) == set(SOLVERS) == set(catalog) and len(groups) == 6, "task mismatch"
)
check(
    {d.name for d in (data / "benchmarks").iterdir() if d.is_dir()} == set(groups),
    "benchmark folders",
)
check({f.stem for f in (data / "manifests").glob("*.json")} == set(groups), "manifest files")
expected = {}
for task, names in groups.items():
    check(names == catalog[task]["groups"] and len(set(names)) == 3, "invalid group list")
    check(
        set(read(data / "manifests" / (task + ".json"))["groups"]) == set(names), "manifest groups"
    )
    check(
        {p.name for p in (data / "benchmarks" / task).glob("*.json.gz")}
        == {g + ".json.gz" for g in names},
        "extra/missing group",
    )
    for group in names:
        rows = list(inputs(task, group))
        balanced = task in ("fssp_gls", "vrptw_lns") or (task == "jssp_gls" and group == "50")
        check(len(rows) == (14 if balanced else 13), f"wrong size {task}/{group}")
        for i, row in enumerate(rows):
            tag = (task.split("_")[0].upper(), group, row["id"])
            check(tag not in expected and row["reference"] > 0, "duplicate or missing reference")
            label = "原始10" if i < 10 else ("新增2" if i < 12 else "本轮补充")
            expected[tag] = (row["reference"], label)
            if task == "fssp_gls":
                check(row["reference_is_proven_optimum"] and
                      row["lower"] == row["reference"] == row["upper"], "PFSP reference")
            if task == "cvrp_aco":
                check(row["optimal"], "unconfirmed CVRP reference")
        if task == "fssp_gls":
            check(sorted(x["m"] for x in rows) == [5] * 7 + [10] * 7, "machine balance")
        if task == "jssp_gls" and group == "50":
            check(sorted(x["m"] for x in rows) == [15] * 7 + [20] * 7, "JSSP machine balance")
        if task == "vrptw_lns":
            check(
                sorted(x["id"][len(group)] for x in rows) == ["1"] * 7 + ["2"] * 7, "Solomon balance"
            )
with (data / "plan.csv").open(encoding="utf-8-sig", newline="") as f:
    header, *lines = csv.reader(f)
observed = {tuple(r[:3]): (float(r[5]), r[9]) for r in lines}
check(
    len(lines) == len(observed) == len(expected) == 241 and observed == expected,
    "plan or reference mismatch",
)
_, jobs, _, _ = build(
    SimpleNamespace(config=config, study=None, models=None, methods=None, tasks=None, groups=None)
)
check(len(jobs) == 432, "unexpected pair count")
print("6 tasks, 18 groups, 241 frozen instances and 432 pairs verified")
