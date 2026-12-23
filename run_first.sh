#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
prepare=0
if [[ ${1:-} == --prepare ]]; then prepare=1; shift; fi
if [[ ${1:-} == --help ]]; then
    echo '首次安装并执行  bash run_first.sh --prepare --gpus 0'
    echo '已有环境或续跑  bash run_first.sh --gpus 0'
    echo '只查看计划      bash run_first.sh plan'
    echo '可选参数        --pairs-per-replica 1 或 --max-models-per-gpu 1'
    exit 0
fi
if [[ ${1:-} == plan || ${1:-} == report ]]; then
    exec bash batches/first_commands.sh "$@"
fi
gpus=0
limits=()
while (( $# )); do
    case "$1" in
        --gpus)
            [[ ${2:-} =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 2
            gpus=$2 ;;
        --pairs-per-replica|--max-models-per-gpu)
            [[ ${2:-} =~ ^[12]$ ]] || exit 2
            limits+=("$1" "$2") ;;
        *) echo "参数错误，请执行 bash run_first.sh --help" >&2; exit 2 ;;
    esac
    shift 2
done
models=Qwen3.5-9B,Qwen3.5-4B
selection=(--models "$models" --methods reevo,hercules,eoh,refineevo)
if (( prepare )); then
    bash setup.sh
    ./verify.sh quick
    ./run.sh fetch "${selection[@]}"
fi
if [[ ! -x .venv/bin/python || ! -x .gpu-env/bin/python ]]; then
    echo '环境未安装，请首次运行时增加 --prepare。' >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
out=$(PYTHONPATH=src .venv/bin/python -B -c 'from ahd.contracts import OUTPUT; print(OUTPUT)')
mkdir -p "$out"
exec 9>"$out/first.lock"
flock -n 9 || { echo '同一输出目录的第一批已在运行。' >&2; exit 1; }
echo "运行日志 $out/first.log，实时对照 $out/first_progress.csv"
{
    echo "开始第一批 $(date -Is)"
    ./run.sh check "${selection[@]}" || exit $?
    ./batch.sh "$models" reevo,refineevo bpp_offline_aco smoke --groups 120 --gpus "$gpus" "${limits[@]}" || exit $?
    bash batches/first_commands.sh --gpus "$gpus" "${limits[@]}" || exit $?
    echo "第一批 12 个子批全部完成 $(date -Is)"
} 2>&1 | .venv/bin/python -uB batches/first_stream.py | tee -a "$out/first.log"
