"""Offline handoff check. No inference, CUDA context or experiment output."""

import sys

from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

from ahd.contracts import MODELS, check, model_dir, read
from ahd.inference.local import attention_module, prepare
from ahd.plan import assets


def check_shards(root):
    index = root / "model.safetensors.index.json"
    mapping = read(index)["weight_map"] if index.exists() else None
    files = set(mapping.values()) if mapping is not None else {"model.safetensors"}
    check(files, f"空权重索引 {index}")
    keys = set()
    for file in sorted(files):
        # Opening a file checks the header and the actual file length without reading tensor data.
        with safe_open(root / file, framework="np") as shard:
            names = set(shard.keys())
            check(names and keys.isdisjoint(names), f"空分片或重复张量 {file}")
            if mapping is not None:
                check(all(mapping.get(k) == file for k in names), f"分片与索引不符 {file}")
            keys.update(names)
    if mapping is not None:
        check(keys == set(mapping), f"索引中存在缺失张量 {index}")


def verify(size):
    if size == "embed":
        root = MODELS / "all-MiniLM-L6-v2"
        check_shards(root)
        check(AutoConfig.from_pretrained(root, local_files_only=True).hidden_size == 384,
              "MiniLM 维度不符")
        AutoTokenizer.from_pretrained(root, local_files_only=True)
        return
    root = model_dir(size)
    assets(size, False)
    check_shards(root)
    cfg = AutoConfig.from_pretrained(root, local_files_only=True)
    attention_module(cfg.model_type)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    check(tok.is_fast and tok.chat_template, "缺少快速分词器或聊天模板")
    fields = ["parent_code", "task", "evolution", "interface", "reflection"]
    text = "\n".join(fields)
    spans = [dict(message=1, start=text.index(k), end=text.index(k)+len(k), region=k)
             for k in fields]
    for i, field in enumerate(fields):
        _, _, target = prepare(tok, dict(
            messages=[dict(role="system", content="Test"), dict(role="user", content=text)],
            spans=spans, branch=i, policy=dict(branches=5, strength=2.0), focus_seed=0,
        ))
        check(target == field, f"分词未命中 {field}")


def main(sizes):
    failed = []
    for size in sizes:
        try:
            verify(size)
        except Exception as exc:
            failed.append(size)
            print(f"未通过 {size}  {exc}", file=sys.stderr)
        else:
            print(f"通过 {size}", flush=True)
    if failed:
        print(f"请检查 AHD_MODELS={MODELS}，补齐对应仓库的文件后重试。", file=sys.stderr)
        return 1
    print("离线文件预检通过。请在目标卡上执行 smoke 确认实际加载和生成。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
