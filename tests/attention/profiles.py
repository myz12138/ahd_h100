"""Run the production loader and decoder against six tiny local BF16 checkpoints."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast,
    Qwen3_5Config, Qwen3_5ForConditionalGeneration,
)

from ahd.contracts import PROFILES
from ahd.inference.local import Model
from ahd.inference.preflight import verify

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(42)
fields = ["parent_code", "task", "evolution", "interface", "reflection"]
text = " ".join(fields)
req = dict(
    messages=[dict(role="user", content=text)], branch=None,
    spans=[dict(message=0, start=text.index(n), end=text.index(n)+len(n), region=n) for n in fields],
    policy=dict(branches=5, strength=2.0), max_tokens=3, temperature=1.0, seed=78, focus_seed=0,
)
vocab = ["[UNK]", "[EOS]", *fields, "start", "finish"]
tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=tok, unk_token="[UNK]", eos_token="[EOS]",
    chat_template="start {% for m in messages %}{{ m.content }} {% endfor %}finish",
)


def exercise(name, profile, path):
    family = profile["type"]
    hybrid = family == "qwen3_5"
    tied = name not in ("Qwen3.5-9B", "Qwen3-14B")
    cfg = dict(vocab_size=64, hidden_size=32, num_attention_heads=2, num_key_value_heads=1,
               head_dim=16, intermediate_size=64, num_hidden_layers=profile["layers"],
               tie_word_embeddings=tied, eos_token_id=63)
    if hybrid:
        cfg.update(linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=1,
                   linear_num_value_heads=2, rope_parameters=dict(rope_type="default",
                   partial_rotary_factor=0.5, rope_theta=10000, mrope_section=[2, 1, 1]))
        config = Qwen3_5Config(text_config=cfg, tie_word_embeddings=tied,
                              vision_config=dict(depth=1, hidden_size=32, num_heads=2,
                                                 intermediate_size=64, out_hidden_size=32))
        original = Qwen3_5ForConditionalGeneration(config)
        decoder = original.model.language_model
    else:
        original = AutoModelForCausalLM.from_config(AutoConfig.for_model(family, **cfg))
        decoder = original.model
    original.to(torch.bfloat16).eval().save_pretrained(path, max_shard_size="512KB")
    if hybrid:
        # Official hybrid checkpoints include an unused multi-token prediction head.
        import json
        from safetensors.torch import save_file

        idx = path / "model.safetensors.index.json"
        index = json.loads(idx.read_text())
        name_mtp = "mtp.layers.0.mlp.down_proj.weight"
        save_file({name_mtp: torch.zeros(2, 2)}, path / "mtp.safetensors")
        index["weight_map"][name_mtp] = "mtp.safetensors"
        idx.write_text(json.dumps(index))
    tokenizer.save_pretrained(path)
    with (patch("ahd.inference.preflight.model_dir", return_value=path),
          patch("ahd.plan.model_dir", return_value=path),
          patch.dict(profile, hidden=32)):
        verify(name)
    with patch("ahd.inference.local.model_dir", return_value=path), patch.dict(os.environ, AHD_CHUNK="4"):
        engine = Model(name, "cpu")
    loaded = engine.model.model.state_dict()
    for k, v in decoder.state_dict().items():
        assert torch.equal(loaded[k], v), k
    assert torch.equal(engine.model.lm_head.weight, original.lm_head.weight)
    assert {1, 63} <= engine.eos
    expected = list(range(3, profile["layers"], 4)) if hybrid else list(range(profile["layers"]))
    assert engine.info["full_attention_ids"] == expected
    if hybrid:
        # Compare complete prefill against two cached chunks followed by decode.
        # FP32 separates state/cache mistakes from BF16 rounding differences.
        with torch.inference_mode():
            ref = engine.model.float()
            ids = torch.arange(1, 18).unsqueeze(0)
            full = ref(ids, use_cache=False).logits[:, -1]
            cache = None
            for part in ids.split([8, 8, 1], dim=1):
                result = ref(part, use_cache=True, past_key_values=cache)
                cache = result.past_key_values
            torch.testing.assert_close(result.logits[:, -1], full, atol=2e-5, rtol=2e-4)
            ref.to(torch.bfloat16)
    native = engine.generate(req)
    assert not native["attention"] and native["input_tokens"] == 7
    assert engine.generate(dict(req, branch=1, policy=dict(branches=5, strength=1.0)))["generated_ids"] == native["generated_ids"]
    for branch, target in enumerate(fields):
        reply = engine.generate(dict(req, branch=branch))
        evidence = reply["attention"]
        assert reply["target"] == target and reply["prompt_sha"] == native["prompt_sha"]
        assert evidence["layer_ids"] == expected and evidence["steps"] == reply["output_tokens"]
        assert evidence["max_error"] < 0.01
    assert engine.generate(req) == native
    print(name, len(expected), "full layers, checkpoint, native, 5 branches and reset passed")


for name, profile in PROFILES.items():
    with TemporaryDirectory() as tmp:
        exercise(name, profile, Path(tmp))
