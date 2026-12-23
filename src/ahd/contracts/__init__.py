import hashlib
import json
import os
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

# Keep experiment artifacts outside the source tree, including on shared disks.
OUTPUT = Path(os.environ.get("AHD_OUTPUT_DIR") or ROOT.with_name(ROOT.name + "_output")).expanduser()
if not OUTPUT.is_absolute():
    raise ValueError("AHD_OUTPUT_DIR 需要使用代码目录外的绝对路径")
OUTPUT = OUTPUT.resolve()
if any(p.resolve().is_relative_to(ROOT) for p in (OUTPUT, OUTPUT / "runs", OUTPUT / "results")):
    raise ValueError("实验输出必须放在代码目录之外，请检查 AHD_OUTPUT_DIR")

DEPS = ROOT / "vendor"
ONLINE = DEPS / "online7"
UP = DEPS / "upstream"
MODELS = Path(os.environ.get("AHD_MODELS", ROOT / "models")).expanduser().absolute()
PY = Path(sys.executable)
TORCH_PY = Path(os.environ.get("AHD_GPU_PY", ROOT / ".gpu-env/bin/python")).absolute()
SOLVERS = json.loads((ROOT / "configs/solvers.json").read_text())
PROFILES = json.loads((ROOT / "configs/models.json").read_text())


def model_dir(key):
    return MODELS / PROFILES[key]["repo"].split("/")[-1]


def encode(obj):
    return json.dumps(
        obj, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        f.write(encode(obj))
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def check(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Policy:
    branches: int = 3
    strength: float = 2.0
    scope: str = "visible"
    groups: int = 2

    def __post_init__(self):
        check(self.branches in (1, 3, 5), "invalid branch count")
        check(1 <= self.strength < float("inf"), "invalid strength")
        check(self.scope in ("visible", "prompt"), "invalid normalization")
        check(
            self.groups == 2 or (self.groups == 1 and self.branches == 5), "invalid context count"
        )
        if self.branches == 1:
            check(self.strength == 1, "pass-through requires unit strength")


@dataclass(frozen=True)
class RunSpec:
    task: str
    method: str
    model: str
    seed: int
    budget: int
    policy: Policy
    dataset_sha: str
    init_sha: str

    def __post_init__(self):
        check(self.budget > 0 and self.model in PROFILES, "invalid run")
        check(self.method in ("reevo", "hercules", "eoh", "refineevo"), "unknown method")
        check(
            self.policy.groups == 2 or self.method == "refineevo", "single group only for RefineEvo"
        )
        check(self.dataset_sha and self.init_sha, "unfrozen input")

    def fingerprint(self):
        return digest(asdict(self))
