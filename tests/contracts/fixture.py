"""Plumbing only. Synthetic completions and ordinal objectives never enter real runs."""

import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

from ahd.contracts import Policy, RunSpec, check, digest
from ahd.engine.runner import run
from ahd.engine.session import Session
from ahd.engine.worker import function
from ahd.enhancement import targets
from ahd.tasks import VRP, inputs, load, seed


def check_parsed(task, code, x):
    """Exercise the actual entry point of the parser output, not just its syntax."""
    import numpy as np

    fn = function(task, code)
    if task == "vrptw_lns":
        core = load(VRP / "core.py")
        destroy, repair = core.compile_pair(fn)
        inst, _ = core.instance(x)
        part, removed = destroy([r[:] for r in x["initial"]], inst, 1)
        check(len(removed) == 1, "destroy output")
        out = repair(part, removed, inst)
        check(out is None or isinstance(out, list), "repair output")
        return
    n = 4
    mat = np.eye(n) + 1
    if task == "fssp_gls":
        guide, jobs = fn(list(range(n)), mat[:, :2], 2, n)
        check(guide.shape == (n, 2) and np.isfinite(guide).all(), "FSSP shape")
        check(
            jobs.ndim == 1
            and jobs.dtype.kind in "iu"
            and 2 <= len(set(jobs)) == len(jobs) <= 5
            and min(jobs) >= 0
            and max(jobs) < n,
            "FSSP jobs",
        )
    elif task == "jssp_gls":
        guide, ops = fn(
            [[(j, k) for j in range(n)] for k in range(2)], mat[:, :2], np.tile([0, 1], (n, 1))
        )
        check(guide.shape == (n, 2) and 2 <= len(ops) <= 5, "JSSP output")
    else:
        args = {
            "bpp_offline_aco": (np.arange(1, n + 1), 6),
            "cvrp_aco": (mat, mat[:, :2], np.arange(n), 8),
            "mkp_aco": (np.arange(n), mat[:, :2] / 4),
        }
        scores = fn(*args[task])
        check(
            scores.shape == ((n,) if task == "mkp_aco" else (n, n)) and np.isfinite(scores).all(),
            "score shape",
        )


def check_prompt(req, binding, task, method):
    texts = [m["content"] for m in req["messages"]]
    all_text = "\n".join(texts)
    if task == "mkp_aco":
        check("Multiple Knapsack" not in all_text, "wrong MKP name")
    if req["branch"] is None:
        return
    regions = {}
    covered = set()
    for s in req["spans"]:
        i, a, b = s["message"], s["start"], s["end"]
        check(0 <= a < b <= len(texts[i]), "field outside message")
        occupied = {(i, j) for j in range(a, b)}
        check(not covered.intersection(occupied), "overlapping focus fields")
        covered.update(occupied)
        regions.setdefault(s["region"], []).append(texts[i][a:b])
    check(
        any(binding["problem"]["description"] in chunk for chunk in regions["task"]),
        "truncated task",
    )
    check(any(binding["fields"] in chunk for chunk in regions["interface"]), "truncated interface")
    if method == "eoh":
        check(all("def " in part for part in regions["parent_code"]), "parent signature missing")
        if task == "fssp_gls":
            check("return new_matrix, perturb_jobs" in all_text, "EoH output names")
        if task in ("bpp_offline_aco", "mkp_aco"):
            check(
                "`heuristics[" not in all_text and "`scores[" in all_text, "ambiguous output names"
            )
    if task == "fssp_gls":
        check("2 to 5 distinct zero-based job indices" in all_text, "missing job constraints")
    if task == "mkp_aco":
        check("Multidimensional Knapsack Problem" in all_text, "missing MKP description")


class Fixture(Session):
    def score(self, code):
        check(code, "missing parsed candidate")
        compile(code, "candidate", "exec")
        if not self.initializing and not getattr(self, "parsed_checked", False):
            check_parsed(self.spec.task, code, self.instances[0])
            self.parsed_checked = True
        value = float(len(self.candidates) + 1)
        rows = [
            dict(id=x["id"], reference=x["reference"], value=value, gap=0,
                 solution=[], status="ok")
            for x in self.instances
        ]
        receipt = dict(status="ok", objective=value, gap=0, instances=rows)
        with patch("ahd.engine.session.score_cases", return_value=receipt):
            return super().score(code)


def check_lineage(session, group):
    from ahd.reporting.audit import events
    from ahd.reporting.lineage import Archive

    folder = session.folder
    config = dict(vars(session.spec), group=group)
    history = list(events(folder.parent / "shared")) + list(events(folder / "events"))
    archive = Archive()
    order = archive.add(config, folder.name, session.instances, history)
    check(len(order) == len(session.candidates) == len(archive.children), "missing child")
    charged = (e for e in history if e["charged"])
    requests = {i: e for i, e in enumerate(charged, 1) if e["phase"] == "generation"}

    def markers(text):
        # Each simulated code contains its unique request seed. Read the actual
        # prompt to verify parent links independently of the recorded UID list.
        return re.findall(r"trial\s*=\s*([0-9]+)", text)

    for cid, row in zip(order, session.candidates, strict=True):
        child = archive.children[cid]
        check(row["uid"] == child["native_uid"] and digest(child["code"]) == row["code_sha"],
              "wrong native individual")
        check(len(archive.instances[cid]) == len(session.instances), "missing results")
        if row["initial"]:
            check(child["arm"] == "shared" and not child["parents"], "shared roots")
            continue
        event = requests[row["generation_call"]]
        record = event["request"]
        prompt = "\n".join(m["content"] for m in record["messages"])
        expected = [v for p in child["parents"] for v in markers(archive.children[p]["code"])]
        check(sorted(markers(prompt)) == sorted(expected), "parent code in prompt")
        check(markers(child["code"]) == [str(record["seed"])], "wrong generating request")
        check([archive.children[p]["native_uid"] for p in child["parents"]] == record["parents"],
              "parent mapping")
        check((child["focus"], child["branch"]) == (event["result"]["target"], record["branch"]),
              "branch mapping")
        check(1 <= child["generation"] <= session.completed_generations + 1, "generation")



def main(root, task, method, arm, k, config=None):
    import time

    time.sleep = lambda _: None  # skip upstream API pacing only in fixture workers
    from ahd.engine.limits import arm_limits, settings_for, validate_limits

    if config:
        validate_limits(config)
        data = list(inputs(task, config["group"], dataset=config["dataset"]))
    else:
        data = [next(inputs(task))]
    fixed_five = method == "refineevo" and k == 5
    spec = RunSpec(
        task,
        method,
        "Qwen3.5-4B",
        2024,
        config["budget"]
        if config
        else {"reevo": 36, "hercules": 38, "eoh": 80, "refineevo": 240}[method],
        Policy(**config["policy"])
        if config
        else Policy(k, 1 if k == 1 else 2, groups=1 if fixed_five else 2),
        digest(data),
        digest(seed(task)),
    )

    def fake(req):
        if "embed" in req:
            return dict(vector=[0.1] * 384)
        if not hasattr(session, "binding"):
            session.binding = json.loads((session.folder / "binding.json").read_text())
        check_prompt(req, session.binding, task, method)
        op = req["op"]
        text = req["messages"][-1]["content"]
        if op == "planning":
            v = (
                dict(
                    needs_improvement=False,
                    confidence=0.95,
                    reasoning="test",
                    improvement_urgency="low",
                )
                if "needs_improvement" in text
                else [
                    dict(
                        strategy="exploration",
                        selected_operators=["op1", "op2", "op3", "op4", "op5"],
                        confidence=0.98,
                        reasoning="test",
                    )
                ]
            )
            answer = "```json\n" + json.dumps(v) + "\n```"
        elif op == "reflection":
            answer = (
                "```json\n"
                + json.dumps(
                    [dict(summary="test", recommendations=["item"], applicable_when="test")] * 2
                )
                + "\n```"
            )
        elif "direction" in op or "reflection" in op or op == "core_abstraction":
            answer = "Test proposal for a different weighting rule."
        else:
            code = seed(task)
            # Simulate a response following EoH's named-output convention. The
            # real parser still receives model responses exactly as generated.
            if method == "eoh" and task == "jssp_gls":
                code = """import numpy as np
def get_matrix_and_operations(machine_sequences, time_matrix, machine_matrix):
    new_matrix = time_matrix.copy()
    operations = [(j, 0) for j in range(min(5, len(time_matrix)))]
    return new_matrix, operations"""
            elif method == "eoh" and task in ("cvrp_aco", "bpp_offline_aco", "mkp_aco"):
                code = code.replace("    return ", "    scores = ") + "\n    return scores"
            code = code.replace("_v1(", "_v2(" if method in ("reevo", "hercules") else "(")
            code = re.sub(
                r"(def [^\n]+\n)",
                lambda m: m[1] + "    trial = " + str(req["seed"]) + "\n",
                code,
                count=1,
            )
            answer = "{Test proposal " + str(req["seed"]) + "}\n```python\n" + code + "\n```"
        target = None
        if req["branch"] is not None:
            target = targets([x["region"] for x in req["spans"]], spec.policy, req["focus_seed"])[
                req["branch"]
            ]
        if method == "refineevo" and k == 5 and req["branch"] == 4:
            regions = {x["region"] for x in req["spans"]}
            fifth = "reflection" if "reflection" in regions else "parent_description"
            check(target == fifth, "RefineEvo did not use the available experience")
        return dict(response=answer, target=target)

    session = Fixture(
        spec,
        Path(root) / arm,
        data,
        fake,
        arm == "enhanced",
        limit=arm_limits(config, arm)["budget"] if config else None,
    )
    result = run(
        session,
        settings_for(config, arm)
        if config
        else dict(
            initial=8,
            population=5 if fixed_five else 4,
            generations=2,
            max_fe=80,
        ),
    )
    from ahd.reporting.audit import events

    shared = list(events(session.folder.parent / "shared"))
    check(all(e["phase"] == "evaluation" for e in shared), "unexpected initialization call")
    seeded = int(method in ("reevo", "hercules"))
    check(len(shared) == 8 + seeded, "wrong initial population size")
    check([e["request"]["code"] for e in shared[seeded:]] ==
          [r["code"] for r in session.initial_bank], "initial code or order changed")
    print(task, method, arm, result["calls"], result["status"], result["evaluations"])
    check(result["calls"] > 0 and result["failures"] == 0, "bad fixture")
    check_lineage(session, config["group"] if config else "test")
    check(session.parsed_checked, "no parsed evolution output")
    if session.expanded:
        check(
            session.binding == json.loads((Path(root) / "native" / "binding.json").read_text()),
            "arm prompt template drift",
        )
        actual = {r["op"] for r in session.records if r.get("target")}
        expected = {
            "eoh": set("e1 e2 m1 m2".split()),
            "refineevo": set("op1 op2 op3 op4 op5".split()),
        }.get(method, {"crossover", "mutate"})
        check(actual == expected, f"operator coverage {actual}")
        check(any(x.get("target") for x in session.records), "no enhanced generation")
        if fixed_five and config and config["budget"] == 200:
            chosen = {r.get("target") for r in session.records if r.get("branch") == 4}
            check(chosen == {"reflection", "parent_description"}, "missing cold or warm coverage")


if __name__ == "__main__":
    from ahd.contracts import ROOT, read

    _, _, task, method, arm, k = sys.argv
    cfg = None
    if k == "5":
        group = read(ROOT / "data/catalog.json")[task]["groups"][0]
        cfg = dict(
            read(ROOT / "configs/methods" / (method + ".json")),
            group=group,
            method=method,
            dataset="optimal_v1",
        )
    main(*sys.argv[1:5], int(k), cfg)
