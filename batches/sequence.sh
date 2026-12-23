#!/usr/bin/env bash
# Sequential by default. Shared batches use a single owner for GPU and CPU leases.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
    cat <<'USAGE'
单组    ./batches/Qwen3.5-4B/reevo.sh [plan|fetch|check|smoke|run|export] [--gpus 0] [--tag r2] [--wait]
顺序    ./batches/sequence.sh Qwen3.5-4B/reevo,Qwen3.5-4B/hercules,Qwen3.5-9B/eoh --gpus 0
同卡共享  ./batches/sequence.sh Qwen3.5-9B/reevo,Qwen3.5-4B/reevo,Qwen3.5-2B/reevo --gpus 0 --share-gpu [--max-models-per-gpu 2] [--pairs-per-replica 2]
范围    --tasks fssp_gls,jssp_gls 或 --tasks fssp_gls --groups 20,50（导出时不带范围）
每批默认按 configs/study.json 执行 6 个任务、18 个独立组，每组固定 13 或 14 例，原生与增强共用。
默认执行 run。run 和 smoke 需要 --gpus。支持 Qwen3-14B、Qwen3.5-2B/4B/9B、Llama3.2-1B/3B。
同一队列先完成 Qwen3.5，再执行 Qwen3，最后执行 Llama。单独提交的批次请遵守相同顺序。
同一组合和标签可续跑。使用新标签开始独立实验，导出时也用相同标签。
USAGE
}

fail() {
    printf '错误：%s\n' "$*" >&2
    exit 2
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# == 0 )); then usage >&2; exit 2; fi
entry='[A-Za-z0-9]+([.][0-9]+)?-[0-9]+B/[[:alnum:]]+'
[[ $1 =~ ^$entry(,$entry)*$ ]] ||
    fail '请用逗号分隔组合，例如 Qwen3.5-4B/reevo,Qwen3.5-4B/eoh'
selection=$1
IFS=, read -r -a batches <<< "$1"
shift
action=run
case ${1:-} in
    plan|fetch|check|smoke|run|export) action=$1; shift ;;
esac

tag=
gpus=
options=()
shared=0
cap=
while (( $# )); do
    case $1 in
        --gpus)
            [[ -z $gpus && ${2:-} =~ ^[0-9]+(,[0-9]+)*$ ]] || fail '请指定物理 GPU 编号，例如 --gpus 0,1'
            gpus=$2
            shift 2 ;;
        --tasks|--groups)
            [[ $action != export && ${2:-} =~ ^[a-zA-Z0-9_-]+(,[a-zA-Z0-9_-]+)*$ ]] || fail "无效范围 $1"
            options+=("$1" "$2"); shift 2 ;;
        --tag)
            [[ -z $tag && ${2:-} =~ ^[a-zA-Z0-9_-]+$ ]] || fail '标签限英文字母、数字、下划线和连字符'
            tag="_$2"
            shift 2 ;;
        --share-gpu) shared=1; shift ;;
        --max-models-per-gpu|--pairs-per-replica)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || fail "$1 需要正整数"
            [[ $1 != --max-models-per-gpu ]] || cap=$2
            options+=("$1" "$2"); shift 2 ;;
        --wait) options+=(--wait); shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "未知参数 $1，请用 --help 查看用法" ;;
    esac
done

# The command can select a subset of the frozen study.
if [[ $action != export ]]; then
    options+=(--config "$PWD/configs/study.json")
fi
# Validate the entire list before starting the first model.
if [[ $action == run || $action == smoke ]]; then
    [[ -n $gpus ]] || fail '请用 --gpus 指定已分配的显卡'
    options+=(--gpus "$gpus")
fi
declare -A seen=()
q35=()
qwen=()
llama=()
for batch in "${batches[@]}"; do
    [[ -x "batches/$batch.sh" ]] || fail "不存在或不可执行的组合 $batch"
    [[ -z ${seen[$batch]:-} ]] || fail "重复组合 $batch"
    seen[$batch]=1
    if [[ $batch == Qwen3.5-* ]]; then q35+=("$batch"); elif [[ $batch == Qwen* ]]; then qwen+=("$batch"); else llama+=("$batch"); fi
done
batches=("${q35[@]}" "${qwen[@]}" "${llama[@]}")

if (( shared )); then
    [[ $action == run || $action == smoke ]] || fail '共享仅用于 run 和 smoke'
    [[ -z $tag ]] || options+=(--tag "${tag#_}")
    exec ./run.sh "$action" --share-gpu --batches "$selection" "${options[@]}"
fi
[[ -z $cap ]] || fail '--max-models-per-gpu 需要 --share-gpu'

for batch in "${batches[@]}"; do
    model=${batch%/*}
    method=${batch#*/}
    study="h100_v1_${model}_${method}${tag}"
    printf '\n[%s] %s   %s\n' "$batch" "$action" "$study"
    if [[ $action == export ]]; then
        ./run.sh export --study "$study"
    else
        ./run.sh "$action" --study "$study" --models "$model" --methods "$method" "${options[@]}"
    fi
done
