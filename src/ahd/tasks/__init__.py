"""Frozen input discovery. Never select data by measured quality."""

import gzip
import importlib.util
import json
from importlib import import_module

from ahd.contracts import DEPS, ONLINE, ROOT, UP, check, digest, read

TASKS = ("cvrp_aco", "bpp_offline_aco", "fssp_gls", "mkp_aco", "vrptw_lns", "jssp_gls")
FSSP_SUPPORT = DEPS / "fssp"
VRP = ONLINE / "vrptw_hard_20261214"
JSSP = ONLINE / "JSSP/ReEvo"
MKP = ONLINE / "MKP"
FSSP = FSSP_SUPPORT / "prompts/fssp_gls"


def module(task):
    check(task in TASKS, "unknown task")
    return import_module("ahd.tasks." + task)


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def seed(task):
    check(task in TASKS, "unknown task")
    if task == "vrptw_lns":
        return (VRP / "seed.py").read_text()
    folder = {"jssp_gls": JSSP / "prompts/jssp_gls", "fssp_gls": FSSP}.get(
        task, UP / "reevo/prompts" / task
    )
    code = (
        (folder / "seed_func.txt")
        .read_text()
        .strip()
        .removeprefix("```python")
        .removesuffix("```")
        .strip()
    )
    return ("import numpy as np\n" if "np." in code and "import numpy" not in code else "") + code


def dataset_paths(dataset):
    check(dataset == "optimal_v1", "unknown dataset")
    base = ROOT / "data"
    return base / "benchmarks", base / "catalog.json", base / "manifests"


def inputs(task, group=None, *, dataset="optimal_v1"):
    """Read only the local frozen groups and reject any change in values or order."""
    check(task in TASKS, "unknown task")
    data, catalog, manifests = dataset_paths(dataset)
    groups = read(catalog)[task]["groups"]
    manifest = read(manifests / (task + ".json"))["groups"]
    if group is None:
        keys = groups if task in ("jssp_gls", "vrptw_lns") else groups[:1]
    else:
        keys = [str(group)]
    for key in keys:
        check(key in groups, "unknown group")
        with gzip.open(data / task / (key + ".json.gz"), "rt", encoding="utf-8") as handle:
            rows = json.load(handle)
        check(digest(rows) == manifest[key]["sha256"], "frozen dataset drift: " + task + "/" + key)
        check(
            12 <= len(rows) == manifest[key]["count"] <= 15
            and digest(rows[:10]) == manifest[key]["original10_sha256"]
            and digest(rows[:12]) == manifest[key]["original12_sha256"]
            and [x["id"] for x in rows[10:]] == manifest[key]["added_ids"],
            "frozen subset drift: " + task + "/" + key,
        )
        yield from rows
