"""Paired scheduler. Each resident replica serves independent trajectories in turn."""

import argparse
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from ahd.contracts import OUTPUT, PROFILES, ROOT, TORCH_PY, check
from ahd.engine import ReplayError, lease
from ahd.engine.pair import execute, frozen, source_lock
from ahd.engine.placement import partition, placement
from ahd.engine.resources import control_affinity, physical_cores, pressure
from ahd.inference.client import BackendError, gpu_lease, inventory, permitted, worker
from ahd.plan import assets, build, key, preflight, safe
from ahd.reporting.export import atomic, export


def smoke(service, embed, strength):
    info, ask = service
    fields = ["parent_code", "task", "evolution", "interface", "reflection"]
    text = ""
    spans = []
    for name in fields:
        value = name + " information."
        spans.append(dict(message=0, start=len(text), end=len(text) + len(value), region=name))
        text += value + "\n"
    for branch in [None, *range(5)]:
        reply = ask(
            dict(
                messages=[dict(role="user", content=text)],
                max_tokens=2,
                temperature=1.0,
                policy=dict(branches=5, strength=strength),
                seed=2024,
                spans=spans,
                focus_seed=1,
                branch=branch,
            )
        )
        check(reply["target"] == (fields[branch] if branch is not None else None), "smoke target")
        if branch is not None:
            check(reply["attention"]["steps"] == reply["output_tokens"], "smoke attention")
            check(reply["attention"]["layer_ids"] == info["full_attention_ids"], "smoke layers")
        else:
            check(not reply["attention"], "native smoke touched attention")
    if embed:
        check(len(ask(dict(embed="test"))["vector"]) == 384, "MiniLM")
    print("smoke passed", info, flush=True)


def launch(args, study, jobs, infer, par):
    devices = args.gpus.split(",") if args.gpus else []
    check(
        devices and all(i.isdigit() for i in devices),
        "specify allocated physical --gpus 0 or --gpus 0,1",
    )
    initial = inventory()
    permitted(devices, initial)
    arms = ("native", "enhanced") if args.arm == "both" else (args.arm,)

    def study_name(c):
        return study[c["model"], c["method"]] if isinstance(study, dict) else study

    names = sorted({study_name(c) for c in jobs})

    def folder(c):
        return OUTPUT / "runs" / study_name(c) / key(c)

    def done(c):
        root = folder(c)
        return all((root / a / "summary.json").exists() for a in arms) and (
            (root / "paired.json").exists()
            or not all((root / a / "summary.json").exists() for a in ("native", "enhanced"))
        )

    sizes = list(dict.fromkeys(c["model"] for c in jobs))
    if args.command == "run":
        for c in jobs:
            root = folder(c)
            if args.arm == "enhanced":
                check((root / "native/summary.json").exists(), "run native first for " + key(c))
            frozen(root / "job.json", dict(config=c, inference=infer, parallel=par))
    failures = []
    stop = threading.Event()

    def paused():
        return stop.is_set() or any((OUTPUT / "runs" / name / "STOP").exists() for name in names)

    def one(c, service, lane_limit):
        root = folder(c)
        print("START", key(c), flush=True)
        try:
            execute(c, study_name(c), lane_limit, infer, service, arms)
        except (Exception, ReplayError, BackendError) as exc:
            atomic(root / "error.txt", f"{type(exc).__name__}: {str(exc).splitlines()[-1:]}")
            atomic(root / "traceback.log", traceback.format_exc())
            print("FAILED", key(c), root / "traceback.log", file=sys.stderr, flush=True)
            failures.append(key(c))
            if isinstance(exc, BackendError):
                raise
        else:
            (root / "error.txt").unlink(missing_ok=True)
            print("DONE", key(c), flush=True)

    shared = getattr(args, "share_gpu", False)
    pairs = getattr(args, "pairs_per_replica", None) or par["pairs_per_replica"]
    limit = (getattr(args, "max_models_per_gpu", None) or len(sizes)) if shared else 1
    smoke_only = args.command == "smoke"
    pending = {}
    for size in sizes:
        todo = [c for c in jobs if c["model"] == size and (smoke_only or not done(c))]
        if todo:
            pending[size] = todo[:1] if smoke_only else todo

    def run_card(device, models, plan, helpers, queues):
        try:
            with ExitStack() as stack:
                dev = [device]
                allocation = stack.enter_context(gpu_lease(dev, models))
                services = {}
                for size in models:
                    check(not paused(), "study stopped")
                    k = device, size
                    print(
                        "LOAD",
                        size,
                        device,
                        "controller",
                        helpers[k],
                        "solvers",
                        plan[k],
                        flush=True,
                    )
                    services[size] = stack.enter_context(
                        worker(
                            size,
                            dev,
                            infer["prefill_chunk"],
                            allocation=allocation,
                            core=helpers[k],
                        )
                    )

                def lane(size, cpus):
                    service = services[size]

                    def guarded(request):
                        if paused():
                            raise BackendError("stopped before the next model request")
                        return service[1](request)

                    try:
                        while not paused():
                            try:
                                c = queues[size].get_nowait()
                            except queue.Empty:
                                return
                            if smoke_only:
                                smoke(
                                    service,
                                    any(
                                        x["method"] == "refineevo" and x["model"] == size
                                        for x in jobs
                                    ),
                                    c["policy"]["strength"],
                                )
                            else:
                                one(c, (service[0], guarded), cpus)
                    except BaseException:
                        stop.set()
                        raise

                tasks = [(s, cpus) for s in models for cpus in plan[device, s]]
                with ThreadPoolExecutor(len(tasks)) as pool:
                    futures = [pool.submit(lane, *item) for item in tasks]
                    for f in futures:
                        f.result()
        except BaseException:
            stop.set()
            raise

    def wave(counts):
        table = inventory()
        permitted(devices, table)
        mem, psi, _ = pressure()
        capacity = mem // (par["min_host_gib"] * 2**30)
        cards = placement(devices, table, counts, capacity, limit)
        if not smoke_only:
            check(shutil.disk_usage(OUTPUT).free >= 2**30, f"输出磁盘空闲不足 1 GiB，请检查 {OUTPUT}")
        if not cards or psi > 1:
            return False
        width = par["max_cores_per_pair"]
        n = sum(map(len, cards.values()))
        slots = sum(min(pairs * sum(s in v for v in cards.values()), counts[s]) for s in counts)
        desired = n if smoke_only else n + slots * width
        with ExitStack() as stack:
            try:
                cores = stack.enter_context(physical_cores(desired, timeout=4))
            except TimeoutError:
                return False
            capacity = min(capacity, len(cores) // (1 if smoke_only else 2))
            cards = placement(devices, table, counts, capacity, limit)
            if not cards:
                return False
            helpers = dict(zip(((i, s) for i, v in cards.items() for s in v), cores))
            if smoke_only:
                plan = {k: [()] for k in helpers}
            else:
                plan = partition(cards, counts, cores, pairs, width)
            queues = {}
            for _, size in helpers:
                if size not in queues:
                    queues[size] = queue.Queue()
                    for c in pending[size]:
                        queues[size].put(c)
            # New threads and control processes inherit only non-solver cores.
            stack.enter_context(control_affinity(helpers.values()))
            started = time.monotonic()
            with ThreadPoolExecutor(len(cards)) as pool:
                futures = [
                    pool.submit(run_card, i, v, plan, helpers, queues) for i, v in cards.items()
                ]
                for f in futures:
                    f.result()
            check(not paused() and all(q.empty() for q in queues.values()), "study stopped")
            print("WAVE", cards, "elapsed_s", round(time.monotonic() - started, 2), flush=True)
            for size in queues:
                del pending[size]
        return True

    try:
        warmed = set()
        validated = set()
        while pending:
            check(not paused(), "STOP file present")
            # Do not require gated Llama files or allocate Llama workers during the Qwen stage.
            qwen = [s for s in pending if PROFILES[s]["type"] == "qwen3_5"]
            if not qwen:
                qwen = [s for s in pending if PROFILES[s]["type"] == "qwen3"]
            selected = qwen or list(pending)
            if not shared:
                selected = selected[:1]
            for size in selected:
                if size not in validated:
                    check(PROFILES[size]["gpus"] == 1, "expected a single-GPU model")
                    needed = PROFILES[size]["min_free_mib"]
                    check(max(initial[i]["total"] for i in devices) >= needed,
                          f"{size} 需要单卡至少 {needed} MiB，所选显卡总容量均不足")
                    assets(size, any(c["model"] == size and c["method"] == "refineevo" for c in jobs))
                    validated.add(size)
            for size in selected:
                if not smoke_only and size not in warmed:
                    c = pending[size][0]
                    source_lock(c["task"], c["method"], size)
                    warmed.add(size)
            if wave({s: len(pending[s]) for s in selected}):
                if not smoke_only:
                    for name in names:
                        export(name, False)
                if failures and qwen and not any(s in pending for s in qwen):
                    break
            elif args.wait:
                mem, psi, _ = pressure()
                rows = inventory()
                gpu = {i: (rows[i]["free"], len(rows[i]["pids"])) for i in devices}
                print(f"等待资源 {selected}，GPU (空闲MiB, 进程数) {gpu}，"
                      f"主存可用 {mem // 2**30} GiB，PSI {psi}，还需空闲物理核。"
                      f"{par['poll_seconds']} 秒后重查", flush=True)
                time.sleep(par["poll_seconds"])
            else:
                raise RuntimeError("No safe GPU/host capacity. Retry or use --wait")
    finally:
        if not smoke_only:
            for name in names:
                export(name, True)
    check(not failures, f"Failed pairs: {failures}")


def batch_plan(args):
    if not args.batches:
        check(not args.tag, "--tag requires --batches")
        return build(args)
    check(
        args.share_gpu and not (args.models or args.methods or args.study),
        "use --batches with --share-gpu only",
    )
    suffix = "_" + safe(args.tag) if args.tag else ""
    names, jobs = {}, []
    for entry in args.batches.split(","):
        model, method = entry.split("/")
        check(
            (model, method) not in names and "," not in model + method, "duplicate or invalid batch"
        )
        opts = argparse.Namespace(**vars(args))
        opts.models, opts.methods = model, method
        check(model and method, "empty model or method")
        study, group, infer, par = build(opts)
        names[model, method] = safe(f"{study}_{model}_{method}{suffix}")
        jobs.extend(group)
    return names, jobs, infer, par


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "fetch", "check", "smoke", "run", "export"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/study.json")
    for k in ("study", "models", "methods", "tasks", "groups", "gpus"):
        parser.add_argument("--" + k)
    parser.add_argument("--arm", choices=["native", "enhanced", "both"], default="both")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--share-gpu", action="store_true", help="允许同一调度器在同卡运行多个模型")
    parser.add_argument("--max-models-per-gpu", type=int)
    parser.add_argument("--pairs-per-replica", type=int)
    parser.add_argument("--batches")
    parser.add_argument("--tag")
    args = parser.parse_args()
    if (
        args.share_gpu
        or args.batches
        or args.tag
        or args.max_models_per_gpu is not None
        or args.pairs_per_replica is not None
    ):
        check(args.command in ("run", "smoke"), "scheduling options require run or smoke")
        check(
            args.max_models_per_gpu is None or (args.share_gpu and args.max_models_per_gpu > 0),
            "--max-models-per-gpu requires --share-gpu and a positive number",
        )
        check(
            args.pairs_per_replica is None or args.pairs_per_replica > 0,
            "positive pair count required",
        )

    if args.command == "export":
        check(
            args.study and not any([args.tasks, args.groups, args.models, args.methods]),
            "export --study NAME exports all registered pairs",
        )
        export(safe(args.study))
        return
    study, jobs, infer, par = batch_plan(args)
    preflight(jobs)
    if args.command == "plan":
        return
    check(TORCH_PY.is_file(), "缺少推理环境，请执行 bash setup.sh")
    if args.command in ("fetch", "check"):
        models = list(dict.fromkeys(c["model"] for c in jobs))
        if any(c["method"] == "refineevo" for c in jobs):
            models.append("embed")
        entry = "ahd.fetch" if args.command == "fetch" else "ahd.inference.preflight"
        result = subprocess.run([str(TORCH_PY), "-B", "-m", entry, *models])
        if result.returncode:
            raise SystemExit(result.returncode)
        return
    if args.command == "smoke":
        launch(args, study, jobs, infer, par)
    else:
        with ExitStack() as leases:
            for name in sorted(study.values()) if isinstance(study, dict) else [study]:
                leases.enter_context(lease(OUTPUT / "runs" / name))
            launch(args, study, jobs, infer, par)


if __name__ == "__main__":
    main()
