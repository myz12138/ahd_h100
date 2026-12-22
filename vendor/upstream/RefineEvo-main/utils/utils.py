import logging
import re
import inspect
import os
import yaml
import importlib
from pathlib import Path
import json
import numpy as np

class AttrDict(dict):
    def __getattr__(self, item):
        try:
            value = self[item]
            if isinstance(value, dict) and not isinstance(value, AttrDict):
                value = AttrDict(value)
                self[item] = value
            return value
        except KeyError:
            raise AttributeError(item)
    def __setattr__(self, key, value):
        if isinstance(value, dict) and not isinstance(value, AttrDict):
            value = AttrDict(value)
        self[key] = value


def instantiate_from_target(cfg_dict: dict):
    """Instantiate a class from a dict containing `_target_` and params."""
    assert isinstance(cfg_dict, dict), "Configuration must be a dict"
    target = cfg_dict.get("_target_")
    assert target, "Missing `_target_` in configuration"
    module_path, class_name = target.rsplit(".", 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    params = {k: v for k, v in cfg_dict.items() if k != "_target_"}
    return cls(**params)


_OC_ENV_PATTERN = re.compile(r"\$\{oc\.env:([^,}]+)(?:,([^}]+))?\}")


def _convert_literal(value):
    if value is None:
        return None
    text = str(value).strip()
    lowered = text.lower()
    if lowered in {"null", "none"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return text


def _resolve_oc_env(value):
    if isinstance(value, dict):
        return {k: _resolve_oc_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_oc_env(item) for item in value]
    if isinstance(value, str):
        full_match = _OC_ENV_PATTERN.fullmatch(value)
        if full_match:
            var_name = full_match.group(1).strip()
            default_raw = full_match.group(2)
            env_value = os.getenv(var_name)
            if env_value is not None:
                return env_value
            return _convert_literal(default_raw)

        def _substitute(match):
            var_name = match.group(1).strip()
            default_raw = match.group(2)
            env_value = os.getenv(var_name)
            if env_value is not None:
                return env_value
            default_value = _convert_literal(default_raw)
            if default_value is None:
                return ""
            return str(default_value)

        return _OC_ENV_PATTERN.sub(_substitute, value)
    return value

def save_json(data, filepath):
    """Save data to JSON file"""
    # Ensure directory exists
    directory = os.path.dirname(filepath)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)
    # Save JSON
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def _safe_load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return _resolve_oc_env(data)


def load_config(config_source: str = "cfg") -> AttrDict:
    """
    Load config.yaml and compose problem / llm_client similar to a simplified Hydra workflow.
    
    Args:
        config_source (str): Directory containing config.yaml or direct path to a yaml file.
    """
    config_path = Path(config_source)
    if config_path.is_dir():
        config_dir = config_path
        config_path = config_dir / "config.yaml"
    else:
        config_dir = config_path.parent

    base = _safe_load_yaml(config_path)

    problem_name = base.get("problem")
    problem_cfg = _safe_load_yaml(config_dir / "problem" / f"{problem_name}.yaml")
    generator_cfg = _safe_load_yaml(config_dir / "llm_client" / "generator_llm.yaml")
    reflector_cfg = _safe_load_yaml(config_dir / "llm_client" / "reflector_llm.yaml")
    planner_cfg = _safe_load_yaml(config_dir / "llm_client" / "planner_llm.yaml")

    composed = AttrDict({
        "algorithm": base.get("algorithm"),
        "n_pop": base.get("n_pop"),
        "pop_size": base.get("pop_size"),
        "init_pop_size": base.get("init_pop_size"),
        "timeout": base.get("timeout"),
        "diversify_init_pop": base.get("diversify_init_pop", False),
        "debug_logging": base.get("debug_logging", False),
        "exp": base.get("exp"),
        "logging": base.get("logging"),
        "problem": problem_cfg,
        "generator_llm": generator_cfg,
        "reflector_llm": reflector_cfg,
        "planner_llm": planner_cfg
    })
    return composed

def setup_logging(config):
    """Initialize logging, supporting both terminal and file output."""
    log_level = getattr(logging, config.logging_level.upper(), logging.INFO)
    log_file = config.paths.logs_dir / "run.log"
    handlers = [
        logging.StreamHandler(),
        logging.FileHandler(log_file, encoding="utf-8"),
    ]
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )
    # Silence verbose HTTP client logging that clutters stdout.
    for noisy_logger in ("httpx", "httpcore", "dashscope"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    logging.info("Log file: %s", str(log_file))
    return log_file

def file_to_string(filename):
    with open(filename, 'r') as file:
        return file.read()


def get_heuristic_name(module, possible_names: list[str]):
    for func_name in possible_names:
        if hasattr(module, func_name):
            if inspect.isfunction(getattr(module, func_name)):
                return func_name


def compute_r1(values):
    """
    Compute lag-1 autocorrelation coefficient r1 for a sequence.
    r1 = sum_t (f_t - \bar f)(f_{t+1} - \bar f) / sum_t (f_t - \bar f)^2
    Only uses non-None values; returns None when insufficient samples or zero variance.
    Args:
        values: list/array of objective values
    Returns:
        float or None
    """
        
    if len(values) < 2:
        return None
    arr = np.asarray(values, dtype=float)
    mean = np.mean(arr)
    dev = arr - mean
    denom = np.dot(dev, dev)
    if denom == 0:
        return None
    numer = np.dot(dev[:-1], dev[1:])
    r1 = float(numer / denom)
    # Limit to [-1, 1] range (numerical stability)
    if r1 > 1:
        r1 = 1.0
    elif r1 < -1:
        r1 = -1.0
    return r1
    
def compute_correlation_length(r1):
    """
    Compute correlation length l = -1 / ln(|r1|) from r1.
    Rules:
    - r1 is None -> return None
    - |r1| == 0 -> return 0
    - |r1| >= 1 -> return None (undefined/infinite)
    Args:
        r1: float, lag-1 autocorrelation coefficient
    Returns:
        float or None
    """
    if r1 is None:
        return None
    a = abs(float(r1))
    if a == 0:
        return 0.0
    if a >= 1.0:
        return None
    return float(-1.0 / np.log(a))


def _extract_json_block(text):
    """
    Extract JSON content from text, supporting multiple formats:
    1. ```json ... ``` code blocks
    2. Direct JSON arrays or objects
    """
    if not text or not isinstance(text, str):
        return text

    # Try to extract ```json ... ``` code block
    match = re.search(r"```json\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Try to extract ```..``` code block (without json marker)
    match = re.search(r"```\s*([\[\{].*?[\]\}])\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Try to directly find JSON array or object
    # Find array starting with [ and ending with ]
    match = re.search(r'(\[\s*\{.*?\}\s*\])', text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Find object starting with { and ending with }
    match = re.search(r'(\{\s*".*?\})', text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # If none found, return original text
    return text.strip()

def _parse_objective(output):
    """Extract numerical objective from evaluation script output."""
    for line in reversed(output.splitlines()):
        candidate = line.strip()
        if not candidate:
            continue
        match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", candidate)
        if match:
            return float(match.group(0))
    raise ValueError("Unable to parse objective value from evaluation output.")

def _ensure_required_imports(code):
    """Automatically add common missing dependencies based on code content."""
    header_lines = []
    stripped_code = code.lstrip()

    needs_numpy = bool(re.search(r"\bnp\.", code))
    has_numpy_import = bool(re.search(r"import\s+numpy\s+as\s+np", code))
    if needs_numpy and not has_numpy_import:
        header_lines.append("import numpy as np")

    if header_lines:
        return "\n".join(header_lines) + "\n\n" + stripped_code
    return code
