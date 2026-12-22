"""Plan one wave. Acquire locks and recheck resources before loading any model."""

from collections import Counter

from ahd.contracts import PROFILES
from ahd.inference.client import SHARED_MARGIN, idle


def placement(devices, table, counts, max_replicas, max_models):
    """Fill unused cards first, then pack different sizes within their reservations."""
    if not max_replicas:
        return {}
    sizes = sorted(counts, key=lambda s: -PROFILES[s]["min_free_mib"])
    cards = {}
    used = Counter()
    reserved = Counter()
    # Prefer distinct sizes to redundant copies. Replicate across idle GPUs only.
    for duplicate in (False, True):
        for _ in range(len(devices) if duplicate else 1):
            for s in sizes:
                if sum(used.values()) >= max_replicas:
                    return cards
                if used[s] >= counts[s]:
                    continue
                need = PROFILES[s]["min_free_mib"]
                choices = []
                for i in devices:
                    row = table[i]
                    residents = cards.get(i, [])
                    if not idle(row, s) or s in residents or len(residents) >= max_models:
                        continue
                    if duplicate and residents:
                        continue
                    spare = row["free"] - reserved[i] - need - (SHARED_MARGIN if residents else 0)
                    if spare >= 0:
                        choices.append((len(residents), spare, i))
                if choices:
                    i = min(choices)[2]
                    cards.setdefault(i, []).append(s)
                    used[s] += 1
                    reserved[i] += need
    return cards


def partition(cards, counts, cores, pairs, width):
    """One controller per replica, then one or more physical cores per pair."""
    replicas = [(i, s) for i, sizes in cards.items() for s in sizes]
    n = len(replicas)
    free = list(cores[n:])
    slots = {k: [] for k in replicas}
    remaining = Counter(counts)
    for _ in range(min(pairs, len(free))):
        for k in replicas:
            if free and remaining[k[1]]:
                slots[k].append([free.pop()])
                remaining[k[1]] -= 1
    for _ in range(width - 1):
        for group in slots.values():
            for lane in group:
                if free:
                    lane.append(free.pop())
    return {k: [tuple(cpus) for cpus in lanes] for k, lanes in slots.items()}
