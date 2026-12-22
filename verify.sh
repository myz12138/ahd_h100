#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
./run.sh plan
p=.venv/bin/python
"$p" tests/dataset.py
"$p" tests/lineage.py
case "${1:-quick}" in
 quick|full)
 "$p" - <<'PY'
import subprocess
from ahd.contracts import TORCH_PY
from ahd.engine.resources import physical_core
with physical_core() as cpu:
    for script in ("tests/attention/check.py","tests/attention/families.py","tests/attention/profiles.py"):
        subprocess.run(["taskset","-c",str(cpu),str(TORCH_PY),script],check=True)
PY
 if [[ ${1:-quick} == full ]]; then
    "$p" tests/schedule.py
    "$p" tests/contracts/matrix.py 5
    "$p" tests/solvers.py
    "$p" tests/roundtrip.py
 fi ;;
 *) echo "usage: ./verify.sh quick|full"; exit 2 ;;
esac
