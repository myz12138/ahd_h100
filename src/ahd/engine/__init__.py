"""Durable replay. Each run must hold its own exclusive lease."""

import fcntl
from contextlib import contextmanager
from pathlib import Path

from ahd.contracts import check, digest, read, save


class ReplayError(BaseException):
    pass


class BudgetStop(BaseException):
    pass


@contextmanager
def lease(folder):
    path = Path(folder)
    path.mkdir(exist_ok=True, parents=True)
    with (path / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield path


class Ledger:
    def __init__(self, path, limit, fingerprint):
        self.path, self.limit = Path(path), limit
        self.count = self.index = 0
        meta = self.path / "identity.json"
        identity = dict(limit=limit, fingerprint=fingerprint)
        if meta.exists():
            check(read(meta) == identity, "run identity changed")
        else:
            save(meta, identity)

    def reserve(self, n):
        if self.count + n > self.limit:
            raise BudgetStop(f"{self.count}/{self.limit}, next batch needs {n}")

    def event(self, phase, request, execute):
        charged = phase in ("generation", "reflection", "direction", "planning")
        check(
            charged or phase in ("initial", "embedding", "evaluation", "selection"),
            "unknown charge",
        )
        self.reserve(int(charged))
        path = self.path / f"{self.index:06d}.json"
        key = digest([phase, request])
        if path.exists():
            record = read(path)
            if (
                record["charged"] != charged
                or record["key"] != key
                or digest(record["result"]) != record["sha"]
                or digest([record["phase"], record["request"]]) != key
            ):
                raise ReplayError(f"replay divergence at {path}")
        else:
            result = execute()
            record = dict(
                key=key,
                phase=phase,
                charged=charged,
                request=request,
                result=result,
                sha=digest(result),
            )
            save(path, record)
        self.index += 1
        self.count += int(charged)
        return record["result"]
