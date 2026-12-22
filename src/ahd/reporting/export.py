"""One small return directory per study. Never send model files or raw prompt ledgers."""

import csv
import io
import os
import statistics
from tempfile import NamedTemporaryFile

from ahd.contracts import OUTPUT, check, digest, encode, read, save
from ahd.engine import lease
from ahd.engine.limits import arm_limits
from ahd.engine.pair import audit
from ahd.plan import key, safe
from ahd.reporting.audit import events, verify_arm
from ahd.reporting.lineage import SUMMARY, Archive


def atomic(p, text):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=p.parent, delete=False, newline=""
    ) as f:
        f.write(text)
    os.replace(f.name, p)


def csvtext(cols, rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=cols)
    writer.writeheader()
    writer.writerows(rows)
    return "\ufeff" + f.getvalue()


def export(study, verify=True):
    base = OUTPUT / "runs" / safe(study)
    out = OUTPUT / "results" / study
    arms = ("native", "enhanced")
    ids = ["task", "group", "method", "model", "seed"]
    metrics = "status budget calls generations evaluations failures winner_id objective gap_pct original10_gap_pct common_gap_pct boosted reflection_boosts reflection_fallbacks partial_contexts input_tokens output_tokens".split()
    fields = (
        ids
        + ["pair_status", "instances", "init_llm_calls"]
        + [a + "_" + m for a in arms for m in metrics]
        + ["delta_pp", "original10_delta_pp", "common_calls", "common_delta_pp", "error"]
    )
    details = ids + [
        "arm",
        "winner_id",
        "instance",
        "reference",
        "objective",
        "gap_pct",
        "iterations",
        "seconds",
        "cpu_seconds",
        "cpu",
    ]
    rows, instances, winners = [], [], []
    configs = {}
    archive = Archive()
    with lease(base / ".export"):
        for job in sorted(base.glob("*/*/*/*/*/job.json")):
            root = job.parent
            data = read(job)
            c = data["config"]
            check(key(c) == root.relative_to(base).as_posix(), "job path mismatch")
            row = {x: c[x] for x in ids}
            rows.append(row)
            row["pair_status"] = "pending"
            if (root / "error.txt").exists():
                row["pair_status"] = "error"
                row["error"] = (root / "error.txt").read_text().strip()[:240]
            paired = root / "paired.json"
            has_pair = paired.is_file()
            completed = [a for a in arms if (root / a / "summary.json").is_file()]
            if verify and has_pair:
                audit(root)
            elif verify:
                for a in completed:
                    verify_arm(root, a)
            if has_pair:
                check(len(completed) == 2, "missing summaries")
                pair = read(paired)
                row["common_calls"] = pair["common_calls"]
                row["pair_status"] = "paired"
            elif completed and row["pair_status"] != "error":
                row["pair_status"] = "partial"
            if completed:
                run = read(root / "run.json")
                data.update(
                    solver=run["solver"],
                    dataset_sha=run["spec"]["dataset_sha"],
                    sources_sha=digest(read(root / "sources.json")),
                    environment=read(root / "environment.json"),
                    model=read(root / "model.json"),
                )
                cases = read(root / "instances.json")
                row["instances"] = len(cases)
                original = run.get("original10_ids")
                if original is not None:
                    check(
                        len(cases) > 10 and original == [x["id"] for x in cases[:10]],
                        "original subset mismatch",
                    )
                    data["original10_ids"] = original
                    data["added_ids"] = [x["id"] for x in cases[10:]]
                shared = list(events(root / "shared"))
                row["init_llm_calls"] = sum(r["phase"] == "initial" for r in shared)
                data["shared_sha"] = digest(shared)
            configs[key(c)] = data
            for arm in arms:
                prefix = arm + "_"
                row[prefix + "budget"] = arm_limits(c, arm)["budget"]
                if arm not in completed:
                    row[prefix + "status"] = "unfinished"
                    continue
                s = read(root / arm / "summary.json")
                for k in ["status", "calls", "evaluations", "failures"]:
                    row[prefix + k] = s[k]
                row[prefix + "generations"] = s["completed_generations"]
                if has_pair:
                    a = pair["arms"][arm]
                    row[prefix + "common_gap_pct"] = a["gap_at_common_calls"]
                    row[prefix + "partial_contexts"] = a["incomplete_contexts"]
                    for k in (
                        "boosted",
                        "reflection_boosts",
                        "reflection_fallbacks",
                        "input_tokens",
                        "output_tokens",
                    ):
                        row[prefix + k] = a.get(k)
                history = shared + list(events(root / arm / "events"))
                receipts = [e["request"] for e in history if e["phase"] == "evaluation"]
                check(len(receipts) == s["evaluations"], "evaluation count mismatch")
                # Pre-instrumentation studies can still return their original winner files.
                if receipts and "uid" not in receipts[0]:
                    check(all("uid" not in r for r in receipts), "mixed lineage formats")
                    order = [None] * len(receipts)
                    data.setdefault("missing_lineage", []).append(arm)
                else:
                    order = archive.add(c, arm, cases, history)
                best = s["best"]
                if not best:
                    if has_pair:
                        row["pair_status"] = "no_score"
                    continue
                row[prefix + "objective"] = (
                    abs(best["objective"]) if c["task"] == "mkp_aco" else best["objective"]
                )
                row[prefix + "gap_pct"] = best["gap"]
                if original is not None:
                    # Summarize the same full-group winner. Never select again on the subset.
                    check([v["id"] for v in best["instances"]] == [x["id"] for x in cases],
                          "winner instance order mismatch")
                    row[prefix + "original10_gap_pct"] = statistics.mean(
                        v["gap"] for v in best["instances"][:10]
                    )
                winner_id = order[best["index"]]
                row[prefix + "winner_id"] = winner_id
                ident = {**{k: c[k] for k in ids}, "arm": arm, "winner_id": winner_id}
                receipt = receipts[best["index"]]
                check(digest(receipt["code"]) == best["code_sha"], "winner code mismatch")
                winners.append(
                    dict(
                        ident,
                        code=receipt["code"],
                        code_sha=best["code_sha"],
                        generation_call=best["generation_call"],
                        initial=best["initial"],
                    )
                )
                for v in best["instances"]:
                    instances.append(
                        dict(
                            ident,
                            instance=v["id"],
                            reference=v["reference"],
                            objective=v["value"],
                            gap_pct=v["gap"],
                            iterations=v["iterations"],
                            seconds=v["seconds"],
                            cpu_seconds=v["cpu_seconds"],
                            cpu=v["cpu"],
                        )
                    )
            if has_pair:
                for name, metric in (
                    ("delta_pp", "gap_pct"),
                    ("original10_delta_pp", "original10_gap_pct"),
                    ("common_delta_pp", "common_gap_pct"),
                ):
                    if all(row.get(a + "_" + metric) is not None for a in arms):
                        row[name] = row["enhanced_" + metric] - row["native_" + metric]
        check(rows, "no jobs in study")
        out.mkdir(exist_ok=True, parents=True)
        save(out / "children.json", archive.children)
        save(out / "instances.json", archive.instances)
        atomic(out / "summary.csv", csvtext(SUMMARY, archive.summary))
        atomic(out / "instances.csv", csvtext(details, instances))
        atomic(out / "winners.jsonl", "".join(encode(w) + "\n" for w in winners))
        save(out / "protocol.json", configs)
        atomic(out / "comparisons.csv", csvtext(fields, rows))
    print("回传目录", out, flush=True)
    return rows
