#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ ${1:-} == --help || $# -lt 3 ]]; then
    echo '用法 ./batch.sh 模型列表 基线列表 任务列表 [plan|fetch|check|smoke|run] [--gpus 0] [--groups 20,50] [--tag 标签]'
    echo '示例 ./batch.sh Qwen3.5-9B,Qwen3.5-4B reevo fssp_gls --gpus 0'
    echo '多个名称用英文逗号分隔，任务填 all 运行全部。默认同卡最多两个模型，每模型最多两对独立实验。'
    [[ ${1:-} == --help ]] && exit 0
    exit 2
fi
for names in "$1" "$2" "$3"; do
    [[ $names =~ ^[a-zA-Z0-9_.-]+(,[a-zA-Z0-9_.-]+)*$ ]] || { echo '列表格式错误' >&2; exit 2; }
done
IFS=, read -ra models <<< "$1"
IFS=, read -ra methods <<< "$2"
tasks=$3
shift 3
action=run
case ${1:-} in plan|fetch|check|smoke|run) action=$1; shift ;; esac
selection=
for m in "${models[@]}"; do
    for b in "${methods[@]}"; do
        selection="${selection:+$selection,}$m/$b"
    done
done
opts=()
[[ $tasks == all ]] || opts+=(--tasks "$tasks")
if [[ $action == run || $action == smoke ]]; then
    opts+=(--share-gpu --wait)
    if [[ " $* " != *" --max-models-per-gpu "* ]]; then opts+=(--max-models-per-gpu 2); fi
fi
exec ./batches/sequence.sh "$selection" "$action" "${opts[@]}" "$@"
