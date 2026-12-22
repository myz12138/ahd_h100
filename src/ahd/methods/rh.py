from omegaconf import OmegaConf

from ahd.bindings import annotate_engine, extract_pair
from ahd.contracts import UP
from ahd.methods.population import Client, population_class


def run(session, problem, settings, work):
    method = session.spec.method
    Engine = population_class(method, session, settings["generations"])
    if session.spec.task == "vrptw_lns":
        import sys

        native = sys.modules[method]
        native.filter_code = lambda code: code
        native.extract_code_from_generator = extract_pair
    cfg = OmegaConf.load(UP / method / "cfg/config.yaml")
    cfg.problem = problem
    cfg.pop_size = (
        session.policy.groups * session.policy.branches
        if session.expanded
        else settings["population"]
    )
    cfg.init_pop_size = settings["initial"]
    cfg.max_fe = settings["max_fe"]
    cfg.mutation_rate = 1 / session.policy.groups if session.expanded else 0.5
    engine = Engine(cfg, str(work), Client(session))
    annotate_engine(engine)
    engine.evolve()
