"""Cooperate with the existing CVRP and MKP/JSSP CPU allocators."""

import fcntl
import os
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

THREADS = {k + "_NUM_THREADS": "1" for k in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "NUMBA", "BLIS")}


def usage():
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        name, *fields = line.split()
        if name.startswith("cpu") and name[3:].isdigit():
            t = list(map(int, fields[:8]))
            result[int(name[3:])] = (t[3], sum(t))
    return result


def pressure():
    mem = (
        int(
            next(
                l.split()[1]
                for l in Path("/proc/meminfo").read_text().splitlines()
                if l.startswith("MemAvailable:")
            )
        )
        * 1024
    )
    base = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[
        -1
    ].strip().lstrip("/")
    for d in (base, *base.parents):
        limit = d / "memory.max"
        if limit.exists() and limit.read_text().strip() != "max":
            mem = min(mem, int(limit.read_text()) - int((d / "memory.current").read_text()))
    psi = float(Path("/proc/pressure/memory").read_text().split()[1].split("=")[1])
    swap = sum(
        int(l.split()[1])
        for l in Path("/proc/vmstat").read_text().splitlines()
        if l.startswith(("pswpin ", "pswpout "))
    )
    return mem, psi, swap


@contextmanager
def physical_cores(width, exclude=(), timeout=600):
    allowed = os.sched_getaffinity(0)
    groups = dict(siblings(cpu) for cpu in sorted(allowed))
    width = min(width, cpu_quota(len(groups)))
    if width < 1:
        raise TimeoutError("CPU quota below one core")
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        before = usage()
        swaps = pressure()[2]
        time.sleep(3)
        after = usage()
        mem, psi, sw = pressure()
        if mem < 4 * 1024**3 or psi > 1 or sw - swaps > 1024:
            continue
        with ExitStack() as held:
            selected = []
            capacity = min(width, max(1, (mem // 2**30 - 2) // 2))
            for label, cores in groups.items():
                if set(cores) & set(exclude):
                    continue
                if any(
                    (after[c][0] - before[c][0]) / max(1, after[c][1] - before[c][1]) < 0.9
                    for c in cores
                ):
                    continue
                with ExitStack() as stack:
                    try:
                        for p in (
                            Path("/tmp") / f"mkp-physical-{min(cores)}.lock",
                            Path("/tmp") / f"cvrp-xml-{os.getuid()}-{label}.lock",
                        ):
                            f = stack.enter_context(p.open("a"))
                            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except (BlockingIOError, PermissionError):
                        continue
                    held.enter_context(stack.pop_all())
                    selected.append(min(set(cores) & allowed))
                    if len(selected) >= capacity:
                        break
            if selected:
                yield selected
                return
    raise TimeoutError("no free physical core")


@contextmanager
def physical_core(exclude=(), timeout=600):
    with physical_cores(1, exclude, timeout) as cpus:
        yield cpus[0]


def siblings(cpu):
    label = (
        Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
    )
    return label, tuple(
        j
        for part in label.split(",")
        for j in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)
    )


def cpu_quota(limit):
    # A wide cpuset can still be throttled by a parent cgroup.
    base = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[
        -1
    ].strip().lstrip("/")
    for d in (base, *base.parents):
        path = d / "cpu.max"
        if path.is_file():
            quota, period = path.read_text().split()
            if quota != "max":
                limit = min(limit, int(quota) // int(period))
    return limit


@contextmanager
def control_affinity(cpus):
    old = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, set(cpus))
        yield
    finally:
        os.sched_setaffinity(0, old)


class ResourceConflict(BaseException):
    """Stop before ledger commit, bypassing candidate error handlers."""


def check_contention(cpu, before, after, seconds, cpu_seconds=None):
    if seconds < 2:
        return
    for sibling in siblings(cpu)[1]:
        if sibling == cpu:
            continue
        idle = after[sibling][0] - before[sibling][0]
        total = after[sibling][1] - before[sibling][1]
        if total and idle < 0.9 * total:
            raise ResourceConflict(f"CPU interference: sibling {sibling} busy on solver core {cpu}")
    if cpu_seconds is not None and cpu_seconds < 0.9 * seconds:
        raise ResourceConflict(
            f"CPU interference: solver {cpu} used {cpu_seconds:.2f}s / {seconds:.2f}s"
        )
