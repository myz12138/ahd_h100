"""One native engine per process. Its mutable state is never shared across arms."""

import logging
import random
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ahd.bindings import prepare
from ahd.contracts import save
from ahd.engine import BudgetStop
from ahd.enhancement import SelectionStop


def run(session, settings):
    from ahd.methods.initial import load_initial

    spec = session.spec
    session.initial_bank = load_initial(spec.task, settings["initial"])
    method = spec.method
    session.folder.mkdir(parents=True, exist_ok=True)
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    logging.disable(logging.WARNING)
    with TemporaryDirectory(dir=session.folder) as tmp, chdir(tmp):
        work = Path(tmp)
        n = max(
            x.get("n", x.get("customers", len(x.get("nodes", x.get("p", [])))))
            for x in session.instances
        )
        problem, fields = prepare(spec.task, method, work, n)
        save(
            session.folder / "binding.json",
            dict(
                initial_sources=[r["source"] for r in session.initial_bank],
                problem=problem,
                fields=fields,
                templates={
                    str(p.relative_to(work)): p.read_text()
                    for p in (work / "prompts").rglob("*.txt")
                },
            ),
        )
        try:
            if method in ("reevo", "hercules"):
                from ahd.methods.rh import run as start

                start(session, problem, settings, work)
            elif method == "eoh":
                from ahd.methods.eoh import run as start

                start(session, problem, settings, work, fields)
            else:
                from ahd.methods.refineevo import run as start

                start(session, problem, settings, work)
            status = "native_end"
        except BudgetStop:
            status = "budget" if session.spent == session.limit else "batch_limit"
        except SelectionStop as exc:
            session.records.append(dict(stop=str(exc), calls=session.spent))
            status = "selection_stop"
        except RuntimeError as exc:
            if not str(exc).startswith(("All individuals are invalid", "Selection failed.")):
                raise
            status = "native_stop"
        if method == "refineevo":
            files = (work / "generations").glob("population_generation_*.json")
            session.completed_generations = max(
                (int(f.stem.split("_")[-1]) for f in files), default=0
            )
        if not any(x["status"] == "ok" for x in session.candidates) and session.spent == 0:
            status = "initialization_failed"
        for name in (
            "strategy_history.json",
            "improvement_history.json",
            "memory.json",
            "planner_summary.json",
        ):
            if (work / name).is_file():
                (session.folder / name).write_bytes((work / name).read_bytes())
    return session.finish(status)
