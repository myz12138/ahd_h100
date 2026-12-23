"""One ordered Qwen3-4B code bank per task. Always rescore on the current instances."""
import ast

from ahd.contracts import ROOT, check, read


def load_initial(task, count):
    bank = read(ROOT / "data/initial" / (task + ".json"))
    rows = bank["candidates"]
    check(bank["task"] == task and bank["model"] == "Qwen3-4B", "wrong initial bank")
    check(len(rows) == count == 8, "incomplete initial bank")
    check(all(r["algorithm"].strip() and r["source"] for r in rows), "missing initial metadata")
    check(len({ast.dump(ast.parse(r["code"])) for r in rows}) == count, "duplicate initial code")
    return rows
