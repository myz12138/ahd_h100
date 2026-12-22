#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
if [[ ! -x .venv/bin/python ]]; then
    echo '缺少求解环境，请先在项目根目录执行 bash setup.sh' >&2
    exit 2
fi
exec .venv/bin/python -B -u -m ahd.cli "$@"
