"""Resolve a compact, explicit experiment matrix. No implicit merging of groups."""

import re

from ahd.contracts import (
    MODELS,
    PROFILES,
    ROOT,
    SOLVERS,
    Policy,
    check,
    model_dir,
    read,
)
from ahd.engine.limits import arm_limits, validate_limits
from ahd.tasks import inputs, seed


def safe(v):
    check(re.fullmatch(r"[A-Za-z0-9_-]+(?:[.][A-Za-z0-9_-]+)?", v), f"invalid name {v}")
    return v


def key(c):
    return "/".join(str(c[x]) for x in ("task", "group", "method", "model", "seed"))


def select(pool, filter_, label):
    items = filter_.split(",") if filter_ else list(pool)
    check(
        items and len(items) == len(set(items)) and set(items) <= set(pool),
        f"unknown/duplicate {label}: {items}",
    )
    return items


def build(args):
    cfg = read(args.config)
    check(
        set(cfg) == set("study models methods groups seeds inference parallel".split()),
        "study schema",
    )
    study = safe(args.study or cfg["study"])
    models = select(cfg["models"], args.models, "models")
    methods = select(cfg["methods"], args.methods, "methods")
    tasks = select(cfg["groups"], args.tasks, "tasks")
    catalog = read(ROOT / "data/catalog.json")
    check(
        set(models) <= set(PROFILES) and set(methods) <= {"reevo", "hercules", "refineevo", "eoh"},
        "unknown model/method",
    )
    check(not args.groups or len(tasks) == 1, "--groups requires one task")
    seeds = cfg["seeds"]
    check(
        seeds
        and len(set(seeds)) == len(seeds)
        and all(type(v) == int and 0 <= v < 2**32 for v in seeds),
        "seeds",
    )
    infer = cfg["inference"]
    check(
        set(infer) == {"max_tokens", "prefill_chunk", "attention", "dtype", "thinking"}
        and infer["attention"] == "eager"
        and infer["thinking"] is False
        and infer["dtype"] == "bfloat16"
        and all(
            type(infer[k]) == int and 0 < infer[k] <= 8192 for k in ("max_tokens", "prefill_chunk")
        ),
        "inference",
    )
    par = cfg["parallel"]
    check(
        set(par) == {"pairs_per_replica", "max_cores_per_pair", "min_host_gib", "poll_seconds"}
        and all(type(v) == int and v > 0 for v in par.values()),
        "parallel limits",
    )
    jobs = []
    for task in tasks:
        groups = select(cfg["groups"][task], args.groups, "groups")
        check(set(groups) <= set(catalog[task]["groups"]), "invalid scale")
        for group in groups:
            for method in methods:
                d = read(ROOT / "configs/methods" / (method + ".json"))
                for model in models:
                    for s in seeds:
                        c = dict(
                            d,
                            task=task,
                            group=group,
                            method=method,
                            model=model,
                            seed=s,
                            dataset="optimal_v1",
                        )
                        validate_limits(c)
                        pol = Policy(**c["policy"])
                        check(
                            pol.branches == 5
                            and pol.strength > 1
                            and pol.groups == (1 if method == "refineevo" else 2),
                            "five-way settings",
                        )
                        jobs.append(c)
    check(len({key(x) for x in jobs}) == len(jobs) > 0, "duplicate jobs")
    return study, jobs, infer, par


def preflight(jobs):
    from ahd.methods.initial import load_initial

    for task, count in sorted({(j["task"], j["settings"]["initial"]) for j in jobs}):
        load_initial(task, count)
    total = 0
    ids = set()
    for task, group in sorted({(j["task"], j["group"]) for j in jobs}):
        seed(task)
        solver = SOLVERS[task]
        check(
            type(solver["timeout"]) == int
            and solver["timeout"] > solver["params"].get("seconds", 0),
            "timeout",
        )
        check(
            all(
                v > 0 and (type(v) == int or (k == "seconds" and type(v) == float))
                for k, v in solver["params"].items()
            ),
            "invalid solver params",
        )
        from inspect import signature

        from ahd.tasks import module

        signature(module(task).solve).bind(None, None, **solver["params"])
        rows = list(inputs(task, group))
        meta = read(ROOT / "data/manifests" / (task + ".json"))["groups"][group]
        check(len(rows) == meta["count"], f"unexpected case count in {task}/{group}")
        for row in rows:
            k = (task, row["id"])
            check(k not in ids and row["reference"] > 0, "duplicate case or reference")
            ids.add(k)
        total += len(rows)
        print(task, group, len(rows))
    calls = [sum(arm_limits(c, a)["budget"] for c in jobs) for a in ("native", "enhanced")]
    print(
        f"{total} cases, {len(jobs)} pairs, max evolution calls native={calls[0]}, enhanced={calls[1]} (initialization excluded)"
    )


def assets(size, embed):
    root = model_dir(size)
    config = read(root / "config.json")
    profile = PROFILES[size]
    text = config.get("text_config", config)
    check(
        config["model_type"] == profile["type"]
        and text["num_hidden_layers"] == profile["layers"]
        and text["hidden_size"] == profile["hidden"],
        f"wrong checkpoint: {root}",
    )
    if profile["type"] == "qwen3_5":
        block = ["linear_attention"] * 3 + ["full_attention"]
        check(text["layer_types"] == block * (profile["layers"] // 4), "unexpected Qwen3.5 layout")
    check((root / "chat_template.jinja").is_file() or
          read(root / "tokenizer_config.json").get("chat_template"), f"missing chat template: {root}")
    for path in [root] + ([MODELS / "all-MiniLM-L6-v2"] if embed else []):
        idx = path / "model.safetensors.index.json"
        chunks = set(read(idx)["weight_map"].values()) if idx.exists() else {"model.safetensors"}
        for name in chunks | {"config.json", "tokenizer.json", "tokenizer_config.json"}:
            f = path / name
            check(f.is_file() and f.stat().st_size > 0, f"missing {f}")
