"""Independent read-back. Fail closed on changes to a scored solution or its provenance."""

import math
import statistics

from ahd.contracts import check, digest, read
from ahd.reporting import gap
from ahd.tasks import module


def events(directory):
    for i, path in enumerate(sorted(directory.glob("[0-9]*.json"))):
        check(path.name == f"{i:06d}.json", "non-contiguous events")
        r = read(path)
        check(
            digest(r["result"]) == r["sha"] and digest([r["phase"], r["request"]]) == r["key"],
            str(path),
        )
        check(
            r["charged"] == (r["phase"] in ("generation", "reflection", "direction", "planning")),
            "charge error",
        )
        yield r


def verify_arm(root, arm):
    spec = read(root / "run.json")["spec"]
    task = spec["task"]
    data = read(root / "instances.json")
    check(digest(data) == spec["dataset_sha"], "dataset mismatch")
    rows = read(root / arm / "candidates.json")
    history = list(events(root / "shared"))
    check(not any(e["charged"] for e in history), "initialization charged")
    check(
        len(history) == read(root / arm / "summary.json")["shared_events"], "initialization length"
    )
    history += list(events(root / arm / "events"))
    index = 0
    spent = 0
    for event in history:
        spent += int(event["charged"])
        req = event["request"]
        result = event["result"]
        if event["phase"] != "evaluation":
            continue
        row = rows[index]
        for field in ("uid", "generation", "operator"):
            check(row.get(field) == req.get(field), "candidate identity drift: " + field)
        check(row["index"] == index and row["code_sha"] == digest(req["code"]), "code drift")
        check(
            row["call"] == req["call"] == spent
            and row["generation_call"] == req["generation_call"],
            "call association",
        )
        check(row["initial"] == (spent == 0), "initial candidate marker")
        check(
            req["dataset"] == spec["dataset_sha"] and all(row[k] == v for k, v in result.items()),
            "record mismatch",
        )
        index += 1
        receipts = result["instances"]
        check(len(receipts) <= len(data), "extra instance receipt")
        failure = next((v["status"] for v in receipts if v["status"] != "ok"), None)
        if result["status"] == "ok":
            check(failure is None and len(receipts) == len(data), "incomplete result")
        else:
            check("objective" not in row and "gap" not in row, "failed candidate scored")
            if result["status"] == "parse_failure":
                check(not receipts and not req["code"], "invalid parser failure")
            else:
                check(failure == result["status"], "failure status mismatch")
        values = []
        gaps = []
        for x, v in zip(data, receipts):
            check(
                v["instance_sha"] == digest(x) and v["code_sha"] == row["code_sha"],
                "data or code hash",
            )
            check(
                (v["id"], v["reference"], v["seed"]) == (x["id"], x["reference"], x["seed"]),
                "instance mismatch",
            )
            if v["status"] != "ok":
                check("value" not in v and "gap" not in v, "failed instance scored")
                continue
            value = module(task).verify_solution(x, v["solution"])
            check(math.isclose(v["value"], value, abs_tol=1e-8, rel_tol=0), "invalid objective")
            values.append(v["value"])
            gaps.append(gap(value, x["reference"], task == "mkp_aco"))
            check(v["gap"] == gaps[-1], "invalid gap")
        if result["status"] != "ok":
            continue
        check(
            result["objective"] == statistics.mean(values) * (-1 if task == "mkp_aco" else 1),
            "ranking",
        )
        check(result["gap"] == statistics.mean(gaps), "mean gap")
    summary = read(root / arm / "summary.json")
    check(index == len(rows) == summary["evaluations"] and spent == summary["calls"], "run counts")
    valid = [r for r in rows if r["status"] == "ok"]
    check(summary["best"] == min(valid, key=lambda r: r["objective"], default=None), "wrong winner")
    check(summary["failures"] == len(rows) - len(valid), "failed count")
    return rows
