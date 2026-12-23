"""ReEvo and Hercules. Delegate evolution, parsing and updating to upstream."""

import inspect
import sys

from ahd.contracts import UP, check
from ahd.engine import BudgetStop
from ahd.enhancement import SelectionStop, select


def population_class(method, session, generation_limit):
    check(method in ("reevo", "hercules"), "population method")
    sys.path.insert(0, str(UP / method))
    if method == "reevo":
        from reevo import ReEvo as Native
    else:
        from hercules import Hercules as Native

    class Paired(Native):
        def init_population(self):
            # Keep both upstream updates and the separate official elite.
            extract = sys.modules[method].extract_code_from_generator

            def individual(code, i):
                return dict(code=code, response_id=i,
                            code_path=f"problem_iter{self.iteration}_code{i}.py",
                            stdout_filepath=f"problem_iter{self.iteration}_stdout{i}.txt")

            self.seed_ind = individual(extract(self.seed_func).replace("v1", "v2"), 0)
            self.population = self.evaluate_population([self.seed_ind])
            check(self.seed_ind["exec_success"], "invalid official seed")
            self.update_iter()
            self.population = self.evaluate_population(
                [individual(row["code"], i) for i, row in enumerate(session.initial_bank)]
            )
            self.update_iter()

        def evaluate_population(self, population):
            for individual in population:
                uid = f"eval_{self.function_evals:03d}"
                individual["uid"] = uid
                self.function_evals += 1
                result = session.evaluate(individual, self.iteration)
                if result is None:
                    self.mark_invalid_individual(individual, "invalid candidate")
                else:
                    individual.update(obj=result, exec_success=True, traceback_msg="")
                session.history.append(individual)
            return population

        def update_iter(self):
            super().update_iter()
            session.updated(
                dict(
                    iteration=int(self.iteration),
                    population=[x["uid"] for x in self.population],
                    elite=self.elitist["uid"],
                    best_obj=self.best_obj_overall,
                    function_evals=self.function_evals,
                    calls=session.spent,
                )
            )

        def choose(self, fn, pop):
            # Both upstream loops gate on candidate evaluations (max_fe), not LLM calls.
            # Check the whole cycle before drawing parents or spending a direction call.
            if session.completed_generations >= generation_limit:
                raise BudgetStop("generation limit")
            old = self.cfg.pop_size
            pairs = session.policy.groups if session.expanded else old
            mutations = int(old * self.mutation_rate)
            core = method == "hercules" and self.function_evals <= self.lamda * self.cfg.max_fe
            session.ledger.reserve(pairs + old + 1 + mutations + int(core))
            try:
                if session.expanded:
                    self.cfg.pop_size = session.policy.groups
                if getattr(session, "historical", False):
                    selected = session.legacy_select(fn, pop, self.iteration)
                elif session.expanded:

                    def draw():
                        items = fn(pop)
                        if items is None:
                            return None
                        return [
                            [(x["uid"], x["code"]) for x in items[i : i + 2]]
                            for i in range(0, len(items), 2)
                        ]

                    by_uid = {p["uid"]: p for p in pop}
                    groups, rejected = select(draw, [2] * session.policy.groups)
                    selected = [by_uid[uid] for group in groups for uid, _ in group]
                    session.rejected = rejected
                else:
                    selected = fn(pop)
            finally:
                self.cfg.pop_size = old
            if selected is None:
                raise SelectionStop("native selection failed")
            pairs = [selected[i : i + 2] for i in range(0, len(selected), 2)]
            self.ties = [a["obj"] == b["obj"] for a, b in pairs]
            session.selected([[x["uid"] for x in pair] for pair in pairs], self.iteration)
            return selected

        def rank_select(self, pop):
            return self.choose(super().rank_select, pop)

        def random_select(self, pop):
            return self.choose(super().random_select, pop)

        def crossover(self, args):
            if session.expanded:
                check(all(len(v) == session.policy.groups for v in args), "parent count mismatch")
                args = tuple([x for x in v for _ in range(session.policy.branches)] for v in args)
            return super().crossover(args)

    return Paired


class Client:
    temperature = 1.0

    def __init__(self, session):
        self.session = session

    def multi_chat_completion(self, messages_list, n=1, temperature=None):
        caller = inspect.currentframe().f_back
        owner, op = caller.f_locals["self"], caller.f_code.co_name
        prompts = [messages_list] if isinstance(messages_list[0], dict) else messages_list
        batch = prompts * n
        s = self.session
        k = s.policy.branches if s.expanded else 1
        if op in ("crossover", "mutate") and s.expanded:
            check(len(batch) == (s.policy.groups if op == "crossover" else 1) * k, "branch count")
            check(
                all(msg == batch[i // k * k] for i, msg in enumerate(batch)), "branch prompt drift"
            )
        if op != "init_population" and s.spent + len(batch) > s.limit:
            raise BudgetStop()
        return s.complete(owner, op, batch, temperature or self.temperature)
