import re
import shutil
from string import Formatter

from omegaconf import OmegaConf

from ahd.contracts import UP, check, read
from ahd.enhancement import Span
from ahd.tasks import FSSP, JSSP, VRP, seed

INPUTS = dict(
    cvrp_aco=["distance_matrix", "coordinates", "demands", "capacity"],
    bpp_offline_aco=["demand", "capacity"],
    mkp_aco=["prize", "weight"],
    fssp_gls=["current_sequence", "time_matrix", "m", "n"],
    jssp_gls=["machine_sequences", "time_matrix", "machine_matrix"],
    vrptw_lns=["routes", "inst", "destroy_num"],
)
OUTPUTS = dict(fssp_gls=["new_matrix", "perturb_jobs"], jssp_gls=["new_matrix", "operations"])


def extract_pair(text):
    hit = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    return hit[1].strip() if hit else text.strip() if "def _destroy" in text else None


def prepare(task, method, folder, n):
    src = UP / ("RefineEvo-main" if method == "refineevo" else method)
    config = src / "cfg/problem" / (task + ".yaml")
    prompts = src / "prompts" / task
    if not config.exists() or not prompts.exists():
        config = UP / "reevo/cfg/problem" / (task + ".yaml")
        prompts = UP / "reevo/prompts" / task
    if task == "jssp_gls":
        spec = read(JSSP / "task.json")
        prompts = JSSP / "prompts/jssp_gls"
    elif task == "vrptw_lns":
        spec = dict(
            problem_name=task,
            problem_type="alns",
            obj_type="min",
            func_name="operator pair",
            description=(VRP / "task.txt").read_text().strip(),
        )
        prompts = VRP / "prompts/vrptw"
    else:
        if task == "fssp_gls":
            config = FSSP.parents[1] / "cfg/problem/fssp_gls.yaml"
            prompts = FSSP
        spec = OmegaConf.to_container(OmegaConf.load(config), resolve=True)
    if task == "mkp_aco":
        spec["pro"] = "Multidimensional Knapsack Problem (MKP)"
        spec["description"] = (
            "Solving the Multidimensional Knapsack Problem (MKP) through stochastic solution sampling. "
            "Select a subset of items to maximize total prize without exceeding the capacity in any dimension."
        )
    spec["problem_size"] = n
    spec.setdefault("pro", task.split("_")[0].upper())
    spec.setdefault("alg", task.split("_")[-1].upper())
    dest = folder / "prompts" / task
    dest.mkdir(parents=True)
    for path in prompts.glob("*.txt"):
        shutil.copy2(path, dest / path.name)
    # Edit only the working copy shared by native and enhanced generation.
    interface = dest / "func_desc.txt"
    if task == "fssp_gls":
        interface.write_text(
            "Given n jobs and m machines, update the processing times and select jobs to perturb "
            "to escape a local optimum and minimize makespan. current_sequence is the current "
            "job order. time_matrix is a NumPy array of shape (n, m) with processing times "
            "for each job on each machine. Return (new_matrix, perturb_jobs). "
            "new_matrix must be a finite NumPy array of shape (n, m). "
            "perturb_jobs must be a one-dimensional NumPy integer array containing "
            "2 to 5 distinct zero-based job indices in [0, n-1]."
        )
    if method == "eoh" and task in ("bpp_offline_aco", "mkp_aco"):
        # Keep the function name heuristics, reserve scores for the returned array.
        interface.write_text(
            interface.read_text()
            .replace("returns a `heuristics` array", "returns a `scores` array")
            .replace("returns `heuristics` of shape", "returns `scores` of shape")
            .replace("`heuristics[", "`scores[")
        )
    if method != "eoh":
        common = dest.parent / "common"
        shutil.copytree(src / "prompts/common", common)
        if method == "refineevo":
            spec["obj_type"] = "min"
            if task == "vrptw_lns":
                p = common / "system_generator.txt"
                p.write_text(
                    p.read_text()
                    .replace(
                        "Follow the exact function signature specified",
                        "Follow both specified operator signatures",
                    )
                    .replace("- Include necessary imports within the function\n", "")
                )
            if task == "mkp_aco":
                spec["description"] += " The evaluator minimizes negative reward."
            if not (src / "prompts" / task).exists():
                (dest / "seed_func.txt").write_text(seed(task).replace("_v1(", "("))
                p = dest / "func_signature.txt"
                p.write_text(p.read_text().replace("_v{version}", ""))
            (dest / "external_knowledge.txt").touch(exist_ok=True)
        if task == "vrptw_lns" and method != "refineevo":
            for p in common.glob("*.txt"):
                text = (
                    p.read_text()
                    .replace("{func_name} functions", "operator pairs")
                    .replace("{func_name} function", "operator pair")
                )
                if p.stem == "user_generator":
                    text = "{problem_desc}\n{func_desc}"
                if p.stem == "seed":
                    text = "{seed_func}\nDesign a new operator pair using the example format."
                if p.stem in ("crossover", "mutation"):
                    action = "Improve" if p.stem == "crossover" else "Mutate"
                    text = (
                        text.split("Please write")[0]
                        .rstrip()
                        .replace("{func_signature0}\n", "")
                        .replace("{func_signature1}\n", "")
                    )
                    text += "\n" + action + " the complete operator pair. Preserve both interfaces."
                p.write_text(text)
    return spec, interface.read_text().strip()


class Tagged(str):
    """Carry field locations out of the original format call, without editing text."""

    def format(self, *args, **fields):
        actual = super().format(*args, **fields)
        pieces = []
        spans = []

        def append(s, region):
            pos = sum(map(len, pieces))
            if s.strip() and region:
                spans.append(Span(1, pos, pos + len(s), region))
            pieces.append(s)

        for literal, key, fmt, conversion in Formatter().parse(self):
            check(not fmt and not conversion, "unsupported template")
            for line in literal.splitlines(keepends=True):
                append(line, None if line.strip().startswith("[") else "evolution")
            if key is None:
                continue
            val = fields[key]
            if key == "user_generator":
                # The task can span multiple paragraphs. Locate the actual
                # interface text in the original, unmodified generator prompt.
                check(val == self.generator, "generator prompt changed")
                append(val[: self.interface_start], "task")
                append(val[self.interface_start :], "interface")
            elif key in ("reflection", "direction"):
                append(val, "reflection")
            elif key in ("worse_code", "better_code", "elitist_code"):
                append(val, "parent_code")
            else:
                append(val, "interface")
        check("".join(pieces) == actual, "format drift")
        result = Tagged(actual)
        result.spans = spans
        return result


def annotate_engine(engine):
    generator = engine.user_generator_prompt
    task_end = generator.index(engine.problem_desc) + len(engine.problem_desc)
    interface_start = generator.index(engine.func_desc, task_end)
    for key in ("crossover_prompt", "mutation_prompt", "mutataion_prompt"):
        if hasattr(engine, key):
            template = Tagged(getattr(engine, key))
            template.generator = generator
            template.interface_start = interface_start
            setattr(engine, key, template)
