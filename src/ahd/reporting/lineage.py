"""Build a portable family tree from the ordered generation and evaluation receipts."""

from collections import Counter

from ahd.contracts import check, digest, encode
from ahd.plan import key

SUMMARY = (
    "id task group method model seed arm generation operator parents context branch focus factor "
    "generation_call status scored_instances total_instances avg_objective avg_gap_pct code_sha"
).split()


def case_rows(cases, result):
    """Include in-flight receipts after a failure. Only undispatched cases lack results."""
    receipts = result["instances"]
    check(len(receipts) <= len(cases), "extra instance receipt")
    if result["status"] == "ok":
        check(len(receipts) == len(cases), "incomplete successful candidate")
    rows = []
    for i, case in enumerate(cases):
        row = dict(instance=case["id"], reference=case["reference"], status="not_scored")
        if i < len(receipts):
            v = receipts[i]
            check((v["id"], v["reference"]) == (case["id"], case["reference"]), "case drift")
            row.update(status=v["status"])
            if v["status"] == "ok":
                row.update(objective=v["value"], gap_pct=v["gap"], solution=v["solution"])
            for field in ("iterations", "seconds", "cpu_seconds", "cpu", "error"):
                if field in v:
                    row[field] = v[field]
        rows.append(row)
    return rows


class Archive:
    def __init__(self):
        self.children = {}
        self.instances = {}
        self.summary = []

    def add(self, config, arm, cases, history):
        """Return IDs in evaluation order. Never match individuals by code or score."""
        prefix = key(config)
        scope = {k: config[k] for k in ("task", "group", "method", "model", "seed")}
        by_uid, calls, order = {}, {}, []
        counts = Counter()
        spent = 0
        for event in history:
            spent += int(event["charged"])
            if event["phase"] == "generation":
                calls[spent] = event
            if event["phase"] != "evaluation":
                continue
            req, result = event["request"], event["result"]
            uid, generation = req["uid"], req["generation"]
            check(uid not in by_uid and uid is not None, "duplicate or missing native ID")
            check(generation >= 0 and (generation == 0) == (spent == 0), "wrong generation")
            check(req["call"] == spent, "evaluation call drift")
            origin = "shared" if generation == 0 else arm
            counts[generation] += 1
            cid = f"{prefix}/{origin}/G{generation:03d}_I{counts[generation]:03d}"
            call = req["generation_call"]
            parents = []
            context = branch = focus = None
            factor = 1.0
            if generation and call is not None:
                check(call in calls, "unknown or reused generation call")
                source = calls.pop(call)
                prompt = source["request"]
                check(prompt["op"] == req["operator"], "operator mismatch")
                check(
                    prompt["parents"] and all(u in by_uid for u in prompt["parents"]),
                    "unknown or missing parent",
                )
                parents = [by_uid[u] for u in prompt["parents"]]
                context, branch = prompt["context"], prompt["branch"]
                focus = source["result"].get("target")
                if focus:
                    factor = prompt["policy"]["strength"]
            elif generation:
                check(
                    not req["code"] and result["status"] == "parse_failure",
                    "scored candidate without generation",
                )
            by_uid[uid] = cid
            order.append(cid)
            rows = case_rows(cases, result)
            objective = result.get("objective")
            if objective is not None and config["task"] == "mkp_aco":
                objective = -objective
            child = dict(
                **scope, arm=origin, native_uid=uid, generation=generation, operator=req["operator"],
                parents=parents, context=context, branch=branch, focus=focus, factor=factor,
                generation_call=call, status=result["status"], code=req["code"],
                code_sha=digest(req["code"]) if req["code"] else None,
                scored_instances=sum(v["status"] == "ok" for v in rows),
                total_instances=len(rows), avg_objective=objective, avg_gap_pct=result.get("gap"),
            )
            if cid in self.children:
                check(
                    origin == "shared" and self.children[cid] == child and self.instances[cid] == rows,
                    "shared initialization drift",
                )
                continue
            self.children[cid] = child
            self.instances[cid] = rows
            summary = dict(child, id=cid, parents=encode(parents))
            self.summary.append({field: summary[field] for field in SUMMARY})
        return order
