#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
case ${1:-all} in all|cpu) ;; *) echo '使用 bash setup.sh 或 bash setup.sh cpu' >&2; exit 2 ;; esac
chmod +x setup.sh run.sh verify.sh batch.sh first.sh run_first.sh batches/first_commands.sh batches/sequence.sh batches/*/*.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
python=${PYTHON:-python3.12}
"$python" -c 'import sys; assert sys.version_info[:2]==(3,12), "Use Python 3.12"'
install_env(){
 local dir=$1 index=$2 req=$3 build=$4
 "$python" -m venv "$dir"
 "$dir/bin/python" -m pip install --index-url "$index" "torch==2.8.0+${build}"
 "$dir/bin/python" -m pip install -r "$req"
 "$dir/bin/python" -m pip check
}
install_env .venv "${CPU_INDEX:-https://download.pytorch.org/whl/cpu}" requirements.txt cpu
if [[ ${1:-all} != cpu ]]; then
 install_env .gpu-env "${GPU_INDEX:-https://download.pytorch.org/whl/cu128}" requirements-gpu.txt cu128
fi
