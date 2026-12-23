"""Reconstruct each trajectory in a fresh process and replay already committed events."""

import json
import os
import subprocess
import sys
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from ahd.contracts import (
    MODELS,
    OUTPUT,
    PROFILES,
    PY,
    ROOT,
    SOLVERS,
    UP,
    Policy,
    RunSpec,
    check,
    digest,
    encode,
    model_dir,
    read,
    save,
    sha,
)
from ahd.engine import lease
from ahd.engine.limits import arm_limits, settings_for, validate_limits
from ahd.engine.resources import THREADS, ResourceConflict
from ahd.inference.client import BackendError
from ahd.plan import safe
from ahd.tasks import (
    FSSP,
    FSSP_SUPPORT,
    JSSP,
    MKP,
    TASKS,
    VRP,
    dataset_paths,
    inputs,
    seed,
)


@lru_cache(maxsize=4096)
def file_digest(p, size, mtime):
    return sha(p)


def source_lock(task, method, model):
    method_root = UP / ("RefineEvo-main" if method == "refineevo" else method)
    files = set((ROOT / "src").rglob("*.py"))
    for root in (
        method_root,
        UP / "reevo/prompts" / task,
        UP / "reevo/problems" / task,
        model_dir(model),
    ):
        for suffix in ("*.py", "*.yaml", "*.txt", "*.json", "*.jinja", "*.model", "*.safetensors"):
            files.update(p for p in root.rglob(suffix) if ".cache" not in p.parts)
    more = {
        "fssp_gls": [
            FSSP_SUPPORT / "official/prob.py",
            *FSSP.glob("*.txt"),
            FSSP.parents[1] / "cfg/problem/fssp_gls.yaml",
        ],
        "vrptw_lns": [
            VRP / "core.py",
            VRP / "seed.py",
            VRP / "task.txt",
            *(VRP / "prompts/vrptw").glob("*.txt"),
        ],
        "mkp_aco": [MKP / "dataset.py", MKP / "vendor/reevo/problems/mkp_aco/aco.py"],
        "jssp_gls": [
            JSSP / "solver.py",
            JSSP / "task.json",
            *(JSSP / "prompts/jssp_gls").glob("*.txt"),
        ],
    }
    files.add(ROOT / "data/initial" / (task + ".json"))
    files.update(more.get(task, []))
    default_cfg = UP / "reevo/cfg/problem" / (task + ".yaml")
    if default_cfg.exists():
        files.add(default_cfg)
    files.update(p for p in method_root.glob("LICENSE*") if p.is_file())
    if method == "refineevo":
        files.update((MODELS / "all-MiniLM-L6-v2").glob("*.*"))
    if method == "eoh":
        files.add(FSSP_SUPPORT / "eoh_src/regions.py")
    files.update([ROOT / "configs/models.json", ROOT / "configs/solvers.json"])

    def name(p):
        return (
            ("models/" + str(p.relative_to(MODELS)))
            if p.is_relative_to(MODELS)
            else str(p.relative_to(ROOT))
        )

    return {
        name(p): file_digest(p, p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(files)
        if p.is_file()
    }


def frozen(path, value):
    if path.exists():
        check(read(path) == value, f"changed input: {path}")
    else:
        save(path, value)


def child(root, arm):
    from ahd.engine.runner import run
    from ahd.engine.session import Session

    cfg = read(root / "run.json")
    args = cfg["spec"]
    args["policy"] = Policy(**args["policy"])
    spec = RunSpec(**args)
    channel = sys.stdout
    sys.stdout = sys.stderr

    def request(data):
        print(encode(data), file=channel, flush=True)
        line = sys.stdin.readline()
        if not line:
            raise BackendError("parent lost")
        return json.loads(line)

    session = Session(
        spec,
        root / arm,
        read(root / "instances.json"),
        request,
        arm == "enhanced",
        limit=arm_limits(cfg, arm)["budget"],
    )
    run(session, settings_for(cfg, arm))


def drive(root, arm, backend, lanes, inference):
    env = dict(
        THREADS,
        PATH="/usr/bin:/bin",
        PYTHONPATH=str(ROOT / "src"),
        PYTHONNOUSERSITE="1",
        PYTHONHASHSEED="0",
        AHD_OUTPUT_DIR=str(OUTPUT),
        AHD_LANES=str(len(lanes) if isinstance(lanes, tuple) else lanes),
        AHD_MAX_TOKENS=str(inference["max_tokens"]),
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
    )
    if isinstance(lanes, tuple):
        env["AHD_RESERVED_CPUS"] = ",".join(map(str, lanes))
    with (root / (arm + ".log")).open("a") as log:
        p = subprocess.Popen(
            [str(PY), "-uB", "-m", "ahd.engine.pair", "_child", str(root), arm],
            env=env,
            stdout=subprocess.PIPE,
            stdin=subprocess.PIPE,
            stderr=log,
            text=True,
        )
        try:
            for line in p.stdout:
                reply = backend(json.loads(line))
                p.stdin.write(encode(reply) + "\n")
                p.stdin.flush()
            status = p.wait()
            if status == os.EX_TEMPFAIL:
                raise BackendError(
                    f"resource contention, lower concurrency and resume, see {log.name}"
                )
            check(status == 0, f"{arm} failed, see {log.name}")
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()


def audit(root):
    from ahd.reporting.audit import verify_arm

    cfg = read(root / "run.json")
    metadata = read(root / "model.json") if (root / "model.json").exists() else {}
    full_ids = metadata.get("full_attention_ids")
    rows = {}
    for arm in ("native", "enhanced"):
        verify_arm(root, arm)
        summary = read(root / arm / "summary.json")
        events = [read(f) for f in sorted((root / arm / "events").glob("[0-9]*.json"))]
        check(
            sum(e["charged"] for e in events) == summary["calls"] <= arm_limits(cfg, arm)["budget"],
            "budget error",
        )
        if "arm_limits" in cfg:
            width = (
                cfg["settings"]["population"]
                if arm == "native"
                else cfg["spec"]["policy"]["groups"] * cfg["spec"]["policy"]["branches"]
            )
            per_cycle = 4 * width if cfg["spec"]["method"] == "eoh" else width + width // 2
            completed = sum(e["phase"] == "evaluation" for e in events) // per_cycle
            check(
                completed
                == summary["completed_generations"]
                <= arm_limits(cfg, arm)["generations"],
                "generation accounting mismatch",
            )
        groups = {}
        for event in events:
            req = event["request"]
            res = event["result"]
            check(
                digest(res) == event["sha"] and digest([event["phase"], req]) == event["key"],
                "event corruption",
            )
            if arm == "native" or event["phase"] != "generation":
                check(not res.get("target"), "accidental boost")
            elif cfg["spec"]["policy"]["branches"] > 1:
                check(
                    res.get("target") and res["attention"]["steps"] == res["output_tokens"],
                    "missing intervention",
                )
                if full_ids is not None:
                    check(res["attention"].get("layer_ids") == full_ids
                          and res["attention"]["layers"] == len(full_ids), "wrong focus layers")
                method = cfg["spec"]["method"]
                if method == "refineevo" or "arm_limits" in cfg:
                    fifth = "parent_description" if method == "eoh" else "reflection"
                    if method == "refineevo" and not res["region_tokens"].get("reflection"):
                        fifth = "parent_description"
                    check(res["region_tokens"].get(res["target"], 0) > 0, "empty focus")
                    expected = ["parent_code", "task", "evolution", "interface", fifth]
                    check(res["target"] == expected[req["branch"]], "wrong fixed focus")
                slots = groups.setdefault(req["context"], {})
                check(
                    slots.setdefault(req["branch"], res["target"]) == res["target"],
                    "retry focus changed",
                )
                check(len(set(slots.values())) == len(slots), "repeated region")
        rows[arm] = dict(
            budget=arm_limits(cfg, arm)["budget"],
            completed_generations=summary.get("completed_generations"),
            generation_limit=arm_limits(cfg, arm)["generations"],
            calls=summary["calls"],
            status=summary["status"],
            initial=summary["shared_events"],
            evaluations=summary["evaluations"],
            failures=summary["failures"],
            boosted=sum(bool(e["result"].get("target")) for e in events),
            reflection_boosts=sum(e["result"].get("target") == "reflection" for e in events),
            reflection_fallbacks=sum(
                cfg["spec"]["method"] == "refineevo"
                and e["result"].get("target") == "parent_description"
                for e in events
            ),
            incomplete_contexts=sum(
                len(v) != cfg["spec"]["policy"]["branches"] for v in groups.values()
            ),
            input_tokens=sum(e["result"].get("input_tokens", 0) for e in events),
            output_tokens=sum(e["result"].get("output_tokens", 0) for e in events),
            embeddings=sum(e["phase"] == "embedding" for e in events),
        )
    shared = [read(f) for f in sorted((root / "shared").glob("[0-9]*.json"))]
    for arm, row in rows.items():
        row["initial_generations"] = sum(e["phase"] == "initial" for e in shared)
        row["initial_embeddings"] = sum(e["phase"] == "embedding" for e in shared)
        row["initial_evaluations"] = sum(e["phase"] == "evaluation" for e in shared)
        row["initial_sha"] = digest(shared)
        row["initial_reused"] = arm == "enhanced"
    check(rows["native"]["initial"] == rows["enhanced"]["initial"], "different initializations")
    cutoff = min(x["calls"] for x in rows.values())
    for arm in rows:
        candidates = read(root / arm / "candidates.json")
        valid = [v for v in candidates if v["call"] <= cutoff and v["status"] == "ok"]
        rows[arm]["gap_at_common_calls"] = (
            min(valid, key=lambda r: r["objective"])["gap"] if valid else None
        )
    frozen(root / "paired.json", dict(common_calls=cutoff, arms=rows))
    return rows


def execute(c, study, lanes, inference, service, arms=("native", "enhanced")):
    expected = {"task", "method", "model", "group", "seed", "budget", "policy", "settings"}
    check(
        expected <= c.keys() <= expected | {"take", "dataset", "arm_limits"},
        "missing or unknown study options",
    )
    check(
        all(type(c[k]) is int for k in ("budget", "seed")) and 0 <= c["seed"] < 2**32,
        "invalid seed/budget",
    )
    validate_limits(c)
    settings = c["settings"]
    check(
        set(settings) == {"initial", "population", "generations", "max_fe"}
        and all(type(x) is int and x > 0 for x in settings.values()),
        "invalid settings",
    )
    check(
        settings["population"] >= 2 and settings["initial"] >= settings["population"],
        "invalid population",
    )
    task, method, model = c["task"], c["method"], c["model"]
    for component in (study, c.get("group"), c["seed"]):
        safe(str(component))
    check(
        task in TASKS and method in ("reevo", "hercules", "eoh", "refineevo") and model in PROFILES,
        "unknown configuration",
    )
    dataset = c["dataset"]
    catalog = read(dataset_paths(dataset)[1])[task]
    check(str(c["group"]) in catalog["groups"], "unknown group")
    check(
        method != "eoh" or c["settings"]["initial"] == 2 * c["settings"]["population"],
        "EoH initializes two batches",
    )
    data = list(inputs(task, str(c["group"]), dataset=dataset))
    if "take" in c:
        check(0 < c["take"] <= len(data), "invalid sample count")
        data = data[: c["take"]]
    check(data and len({d["id"] for d in data}) == len(data), "empty or duplicate cases")
    root = OUTPUT / "runs" / study / task / str(c.get("group")) / method / model / str(c["seed"])
    with lease(root):
        sources = source_lock(task, method, model)
        settings = c["settings"]
        frozen(root / "protocol.json", dict(catalog, solver=SOLVERS[task]))
        import importlib.metadata as md

        frozen(
            root / "environment.json",
            dict(
                python=sys.version,
                packages={
                    name: md.version(name)
                    for name in [
                        "numpy",
                        "scipy",
                        "torch",
                        "numba",
                        "omegaconf",
                        "joblib",
                        "scikit-learn",
                    ]
                },
            ),
        )
        spec = RunSpec(
            task,
            method,
            model,
            c["seed"],
            c["budget"],
            Policy(**c["policy"]),
            digest(data),
            digest(
                [seed(task), settings, sources] + ([c["arm_limits"]] if "arm_limits" in c else [])
            ),
        )
        frozen(root / "sources.json", sources)
        frozen(root / "instances.json", data)
        plan = dict(
            solver=SOLVERS[task],
            spec=asdict(spec),
            settings=settings,
            inference=inference,
            group=c["group"],
        )
        if len(data) > 10:
            plan["original10_ids"] = [x["id"] for x in data[:10]]
        for key in ("arm_limits", "dataset"):
            if key in c:
                plan[key] = c[key]
        frozen(root / "run.json", plan)
        pending = [arm for arm in arms if not (root / arm / "summary.json").exists()]
        if pending:
            info, backend = service
            frozen(root / "model.json", info)
            for arm in pending:
                drive(root, arm, backend, lanes, inference)
                from ahd.reporting.audit import verify_arm

                verify_arm(root, arm)
        if all((root / side / "summary.json").exists() for side in ("native", "enhanced")):
            return audit(root)
        return None


if __name__ == "__main__" and sys.argv[1:2] == ["_child"]:
    try:
        child(Path(sys.argv[2]), sys.argv[3])
    except ResourceConflict as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(os.EX_TEMPFAIL) from exc
