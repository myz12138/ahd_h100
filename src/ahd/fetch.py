"""Explicit download only. Respect HF_TOKEN and gated model permissions."""

import sys

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from ahd.contracts import MODELS, PROFILES

for key in sys.argv[1:]:
    repo = "sentence-transformers/all-MiniLM-L6-v2" if key == "embed" else PROFILES[key]["repo"]
    try:
        snapshot_download(
            repo,
            local_dir=MODELS / repo.split("/")[-1],
            allow_patterns=["model*.safetensors", "*.json", "*.jinja", "*.txt", "tokenizer.model"],
            ignore_patterns=["onnx/*", "openvino/*", "original/*", "*.bin", "*.pth"],
        )
    except HfHubHTTPError as exc:
        if isinstance(exc, GatedRepoError) or getattr(exc.response, "status_code", None) in (401, 403):
            sys.exit(f"无权下载 {repo}。请在 https://huggingface.co/{repo} 获得访问权限，"
                     "并使用已授权账号的 HF_TOKEN 或预先放好本地权重。")
        raise
