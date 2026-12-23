"""转发运行日志，按已写入的配对回执更新对照表。"""
import csv
import json
import os
import sys
import queue
import threading
import time
from pathlib import Path
from first import BATCHES, MODELS, ROOT

OUT = Path(os.environ.get("AHD_OUTPUT_DIR") or ROOT.with_name(ROOT.name + "_output")).expanduser()
CFG = json.loads((ROOT / "configs/study.json").read_text())
FIELDS = ["子批", "模型", "基线", "任务", "组别", "种子", "原生Gap%", "增强Gap%", "变化(百分点)",
          "原生调用", "增强调用", "共同调用", "同调用变化(百分点)", "原生状态", "增强状态"]


def expected():
    for n, (method, tasks) in BATCHES.items():
        for model in MODELS:
            base = OUT / "runs" / f"{CFG['study']}_{model}_{method}_first{n}"
            for task in tasks:
                for group in CFG["groups"][task]:
                    for seed in CFG["seeds"]:
                        yield (n, model, method, task, group, str(seed)), base/task/group/method/model/str(seed)


def delta(a, b):
    return None if a is None or b is None else b - a


def fmt(v):
    return "—" if v is None else f"{v:.5f}"


def refresh(paths, rows, initial=False):
    changed = initial
    for key, root in paths.items():
        if key in rows or not (root / "paired.json").is_file():
            continue
        pair = json.loads((root / "paired.json").read_text())
        arms = ("native", "enhanced")
        n, e = [pair["arms"][arm] for arm in arms]
        a, b = [(json.loads((root / arm / "summary.json").read_text())["best"] or {}).get("gap")
                for arm in arms]
        diff = delta(n["gap_at_common_calls"], e["gap_at_common_calls"])
        rows[key] = [*key, a, b, delta(a, b), n["calls"], e["calls"], pair["common_calls"],
                     diff, n["status"], e["status"]]
        changed = True
        if not initial:
            print(f"[已完成 {len(rows)}/{len(paths)}] {' '.join(key)}  "
                  f"原生 Gap {fmt(a)}%  增强 Gap {fmt(b)}%  变化 {fmt(delta(a,b))} 个百分点  "
                  f"调用 {n['calls']}/{e['calls']}  同为 {pair['common_calls']} 次时变化 {fmt(diff)} 个百分点  "
                  f"状态 {n['status']}/{e['status']}", flush=True)
    if changed:
        tmp = OUT / "first_progress.csv.tmp"
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            writer.writerows(rows[k] for k in paths if k in rows)
        tmp.replace(OUT / "first_progress.csv")
    if initial:
        print(f"已有 {len(rows)}/{len(paths)} 对结果，按原标签续跑。", flush=True)


def progress(paths, rows):
    for key, root in paths.items():
        if key in rows or not (root / "run.json").exists():
            continue
        scores = []
        for name in ("shared", "native/events", "enhanced/events"):
            calls, valid = 0, []
            for f in sorted((root / name).glob("[0-9]*.json")):
                event = json.loads(f.read_text())
                calls += int(event["charged"])
                if event["phase"] == "evaluation" and event["result"]["status"] == "ok":
                    result = event["result"]
                    valid.append((result["objective"], result["gap"]))
            if name == "shared":
                initial = valid
            else:
                summary = root / name.split("/")[0] / "summary.json"
                if summary.exists():
                    result = json.loads(summary.read_text())
                    gap = (result["best"] or {}).get("gap")
                    scores.append(f"{result['calls']}次 Gap {fmt(gap)}% {result['status']}")
                    continue
                if not calls:
                    scores.append("尚无调用")
                    continue
                best = min(initial + valid, key=lambda x: x[0], default=(None, None))
                scores.append(f"{calls}次 Gap {fmt(best[1])}%")
        print(f"[阶段进度] {' '.join(key)}  原生 {scores[0]}  增强 {scores[1]}", flush=True)


def stream():
    lines = queue.Queue()

    def read():
        try:
            for line in sys.stdin:
                lines.put(line)
        finally:
            lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    paths, rows = dict(expected()), {}
    refresh(paths, rows, initial=True)
    deadline = time.monotonic() + 300
    while True:
        try:
            line = lines.get(timeout=max(0, deadline-time.monotonic()))
        except queue.Empty:
            line = ""
        if line is None:
            break
        if line:
            print(line, end="", flush=True)
        if "DONE " in line or "已核对" in line:
            refresh(paths, rows)
        if time.monotonic() >= deadline:
            refresh(paths, rows)
            progress(paths, rows)
            deadline = time.monotonic() + 300
    refresh(paths, rows)
    if len(rows) != len(paths):
        sys.exit(f"当前完成 {len(rows)}/{len(paths)} 对。请检查日志并用原命令续跑。")


if __name__ == "__main__":
    stream()
