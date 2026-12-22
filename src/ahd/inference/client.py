"""GPU leases belong to the scheduler. Each resident model has its own process."""

import csv
import fcntl
import json
import os
import subprocess
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from ahd.contracts import MODELS, PROFILES, ROOT, TORCH_PY, check, encode
from ahd.engine.resources import THREADS, physical_core, pressure


class BackendError(BaseException):
    """Escape upstream retry handlers for malformed model responses."""


def smi(kind, fields):
    data = subprocess.check_output(
        ["nvidia-smi", "--query-" + kind + "=" + fields, "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    )
    return [row for row in csv.reader(data.splitlines(), skipinitialspace=True) if row]


def inventory():
    table = {}
    for i, uid, free, total, busy in smi("gpu", "index,uuid,memory.free,memory.total,utilization.gpu"):
        table[i] = dict(uid=uid, free=int(free), total=int(total), busy=int(busy), pids=set())
    by_uid = {r["uid"]: r for r in table.values()}
    for uid, pid in smi("compute-apps", "gpu_uuid,pid"):
        if uid in by_uid:
            by_uid[uid]["pids"].add(int(pid))
    return table


def permitted(devices, table):
    check(len(devices) == len(set(devices)) and devices, "unique physical GPU indices required")
    check(all(i in table for i in devices), f"未知 GPU，当前物理编号为 {list(table)}")
    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        mask = os.environ.get(key)
        if mask is not None and mask != "all":
            allowed = mask.split(",")
            check(
                all(i in allowed or table[i]["uid"] in allowed for i in devices),
                f"GPU outside {key} allocation",
            )


def idle(row, size):
    return not row["pids"] and row["free"] >= PROFILES[size]["min_free_mib"] and row["busy"] <= 10


# Profiles already include per-model working memory. Keep an additional reserve
# for concurrent CUDA contexts on a shared card.
SHARED_MARGIN = 4096


class Allocation:
    def __init__(self, devices, table):
        self.devices = tuple(devices)
        self.ids = [table[i]["uid"] for i in devices]
        self.members = {}
        self.lock = threading.Lock()

    def validate(self, table, need=0):
        with self.lock:
            ours = {p.pid for p in self.members if p.poll() is None}
        for i, uid in zip(self.devices, self.ids):
            row = table[i]
            if row["uid"] != uid or row["pids"] - ours:
                raise BackendError(f"GPU {i} changed or has an unregistered process")
            if row["free"] < need:
                raise BackendError(f"GPU {i} has insufficient free VRAM ({need} MiB needed)")


@contextmanager
def gpu_lease(devices, sizes):
    table = inventory()
    permitted(devices, table)
    check(sizes and all(PROFILES[s]["gpus"] == len(devices) for s in sizes), "wrong GPU count")
    allocation = Allocation(devices, table)
    required = sum(PROFILES[s]["min_free_mib"] for s in sizes)
    if len(sizes) > 1:
        required += SHARED_MARGIN
    with ExitStack() as locks:
        for uid in sorted(allocation.ids):
            fd = locks.enter_context((Path("/tmp") / ("ahd-" + uid + ".lock")).open("a"))
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for n in range(3):
            if n:
                time.sleep(1)
            table = inventory()
            allocation.validate(table, required)
            check(all(table[i]["busy"] <= 10 for i in devices), "GPU unavailable")
        yield allocation


@contextmanager
def worker(size, devices, chunk=256, *, allocation=None, core=None):
    with ExitStack() as locks:
        ids = []
        if devices:
            if allocation is None:
                allocation = locks.enter_context(gpu_lease(devices, [size]))
            check(
                tuple(devices) == allocation.devices and len(devices) == PROFILES[size]["gpus"],
                "wrong GPU lease",
            )
            ids = allocation.ids
            allocation.validate(
                inventory(),
                PROFILES[size]["min_free_mib"] + (SHARED_MARGIN if allocation.members else 0),
            )
        else:
            check(
                pressure()[0] > (PROFILES[size]["min_free_mib"] + 4096) * 1024**2,
                "not enough host memory for CPU check",
            )
        if core is None:
            core = locks.enter_context(physical_core())
        env = dict(
            THREADS,
            PATH="/usr/bin:/bin",
            PYTHONPATH=str(ROOT / "src"),
            AHD_MODELS=str(MODELS),
            AHD_CHUNK=str(chunk),
            CUDA_VISIBLE_DEVICES=",".join(ids),
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        if "LD_LIBRARY_PATH" in os.environ:
            env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
        p = subprocess.Popen(
            [
                "taskset",
                "-c",
                str(core),
                str(TORCH_PY),
                "-uB",
                "-m",
                "ahd.inference.local",
                size,
                "cuda" if ids else "cpu",
            ],
            env=env,
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

        def receive():
            line = p.stdout.readline()
            if not line:
                raise BackendError("local model exited")
            reply = json.loads(line)
            if "error" in reply:
                raise BackendError(reply["error"])
            return reply

        lock = threading.Lock()

        def request(payload):
            with lock:
                try:
                    if ids:
                        allocation.validate(inventory(), 1024 if len(allocation.members) > 1 else 0)
                    p.stdin.write(encode(payload) + "\n")
                    p.stdin.flush()
                    reply = receive()
                except Exception as e:
                    raise BackendError(str(e)) from e
                if "prompt_error" in reply:
                    # Fail this pair explicitly, without stopping other GPU queues.
                    raise ValueError(f"{payload.get('op')} prompt: {reply['prompt_error']}")
                return reply

        try:
            if ids:
                with allocation.lock:
                    allocation.members[p] = size
            info = receive()
            if ids:
                allocation.validate(inventory())
            check(info["size"] == size, "wrong local model")
            yield info, request
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            if ids:
                with allocation.lock:
                    allocation.members.pop(p, None)
