"""第一批。一次仅运行指定子批，共用既有实验调度器和断点。"""
import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

MODELS = ("Qwen3.5-9B", "Qwen3.5-4B")
METHODS = ("reevo", "hercules", "eoh", "refineevo")
TASKS = (("bpp_offline_aco", "mkp_aco"), ("fssp_gls", "jssp_gls"), ("cvrp_aco", "vrptw_lns"))
BATCHES = {f"{3*i+j+1:02}": (method, tasks)
           for i, method in enumerate(METHODS) for j, tasks in enumerate(TASKS)}
ROOT = Path(__file__).resolve().parents[1]


def verify(number, method, tasks, groups):
    cfg = json.loads((ROOT / "configs/study.json").read_text())
    output = Path(os.environ.get("AHD_OUTPUT_DIR") or ROOT.with_name(ROOT.name + "_output"))
    errors = []
    print("模型 任务 组别 原生Gap% 增强Gap% 实际调用(原生/增强) 同调用差值(百分点) 原生状态 增强状态")
    for model in MODELS:
        f = output / "results" / f"{cfg['study']}_{model}_{method}_first{number}" / "comparisons.csv"
        print(f)
        if not f.is_file():
            errors.append(f"缺少 {f}")
            continue
        with f.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        want = {(model, method, t, g, str(seed)) for t in tasks
                for g in groups or cfg["groups"][t] for seed in cfg["seeds"]}
        seen = set()
        for r in rows:
            key = tuple(r[k] for k in ("model", "method", "task", "group", "seed"))
            if groups and key not in want:
                continue
            if key in seen or key not in want or r["pair_status"] not in ("paired", "no_score"):
                errors.append(f"{key} 重复、范围错误或未完成 {r['pair_status']}")
            seen.add(key)
            print(model, r["task"], r["group"], r["native_gap_pct"] or "—",
                  r["enhanced_gap_pct"] or "—", r["native_calls"] + "/" + r["enhanced_calls"],
                  r["common_delta_pp"] or "—", r["native_status"], r["enhanced_status"], r["pair_status"])
        if want - seen:
            errors.append(f"缺少 {sorted(want-seen)}")
    if errors:
        raise SystemExit("\n".join(errors))
    print("首组检查完成，下一步执行 01。" if groups else f"子批 {number} 已核对，未自动启动下一批。")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("number", choices=["pilot", *BATCHES])
    p.add_argument("action", choices=["plan", "run", "report"], nargs="?", default="run")
    p.add_argument("--gpus", default="0")
    p.add_argument("--pairs-per-replica", type=int, choices=(1, 2), default=2)
    p.add_argument("--max-models-per-gpu", type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    pilot = args.number == "pilot"
    number = "01" if pilot else args.number
    method, tasks = BATCHES[number]
    groups = ("120",) if pilot else ()
    if pilot:
        tasks = ("bpp_offline_aco",)
    if args.action != "report":
        cmd = ["./batch.sh", ",".join(MODELS), method, ",".join(tasks), args.action,
               "--tag", "first" + number]
        if groups:
            cmd.extend(["--groups", ",".join(groups)])
        if args.action == "run":
            cmd.extend(["--gpus", args.gpus, "--pairs-per-replica", str(args.pairs_per_replica),
                        "--max-models-per-gpu", str(args.max_models_per_gpu)])
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
    if args.action != "plan":
        verify(number, method, tasks, groups)


if __name__ == "__main__":
    main()
