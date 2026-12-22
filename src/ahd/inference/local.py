"""Serial JSON-lines worker, stdin/stdout only. Set CUDA_VISIBLE_DEVICES in caller."""

import contextlib
import importlib
import json
import os
import sys
import traceback

from ahd.contracts import (
    MODELS,
    PROFILES,
    Policy,
    check,
    digest,
    encode,
    model_dir,
    sha,
)
from ahd.enhancement import Span, targets, token_map


class PromptError(ValueError):
    """A request rejected before inference leaves the model available to other pairs."""


def prepare(tokenizer, request):
    messages = request["messages"]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        date_string="01 Jan 2024",
    )
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    labels = token_map(
        messages, rendered, encoded["offset_mapping"], [Span(**s) for s in request["spans"]]
    )
    target = None
    if request["branch"] is not None:
        options = targets(labels, Policy(**request["policy"]), request["focus_seed"])
        target = options[request["branch"]]
    return encoded.input_ids, labels, target


def attention_module(kind):
    check(kind in {"llama", "qwen3_5", "qwen3"}, "unsupported architecture")
    return importlib.import_module(f"transformers.models.{kind}.modeling_{kind}")


def placement(config, cards):
    """Contiguous layer sharding. One interconnect boundary, no CPU/disk offload."""
    if cards == 1:
        return {"": 0}
    check(cards == 2 and not config.tie_word_embeddings, "expected untied dual-GPU checkpoint")
    result = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1}
    result.update(
        {
            f"model.layers.{i}": int(i >= config.num_hidden_layers // 2)
            for i in range(config.num_hidden_layers)
        }
    )
    return result


class Model:
    def __init__(self, size, device):
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        profile = PROFILES[size]
        root = model_dir(size)
        config = AutoConfig.from_pretrained(root, local_files_only=True)
        check(config.model_type == profile["type"], "model family mismatch")
        self.module = attention_module(config.model_type)
        text = config.get_text_config()
        layout = getattr(text, "layer_types", None) or ["full_attention"] * text.num_hidden_layers
        check(len(layout) == text.num_hidden_layers and
              set(layout) <= {"linear_attention", "full_attention"}, "unsupported text layout")
        self.full_ids = [i for i, kind in enumerate(layout) if kind == "full_attention"]
        hybrid = config.model_type == "qwen3_5"
        expected = list(range(3 if hybrid else 0, text.num_hidden_layers, 4 if hybrid else 1))
        check(self.full_ids and self.full_ids == expected, "unexpected full attention layers")
        self.limit = text.max_position_embeddings
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        check(
            self.tokenizer.is_fast and self.tokenizer.chat_template, "fast chat tokenizer required"
        )
        cards = 0 if device == "cpu" else profile["gpus"]
        if cards:
            check(
                torch.cuda.device_count() == cards and torch.cuda.is_bf16_supported(),
                "CUDA/BF16 mismatch",
            )
        mapping = placement(text, cards) if cards else {"": "cpu"}
        # Transformers maps model.language_model.* to model.* for the text-only decoder.
        # Keep the original hybrid cache, recurrent layers and output gates intact.
        loader = transformers.Qwen3_5ForCausalLM if hybrid else AutoModelForCausalLM
        self.model, load = loader.from_pretrained(
            root,
            config=text,
            output_loading_info=True,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            device_map=mapping,
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            check(not load.get(key), f"{size} {key}: {load.get(key)}")
        self.model.eval()
        if cards:
            check(
                {p.device.index for p in self.model.parameters()} == set(range(cards)),
                "sharding/offload",
            )
        self.device = self.model.get_input_embeddings().weight.device
        self.chunk = int(os.environ.get("AHD_CHUNK", "256"))
        stop = self.model.generation_config.eos_token_id
        self.eos = {self.tokenizer.eos_token_id}
        for ids in (stop, text.eos_token_id):
            self.eos.update(ids if isinstance(ids, list) else [ids])
        self.eos.discard(None)
        check(self.eos and self.chunk > 0, "invalid EOS or chunk")
        self.info = dict(
            repo=profile["repo"],
            gpu_count=cards,
            architecture=config.model_type,
            gpu_types=[torch.cuda.get_device_name(i) for i in range(cards)],
            size=size,
            config=sha(root / "config.json"),
            dtype=str(self.model.dtype),
            layers=text.num_hidden_layers,
            full_attention_ids=self.full_ids,
            eos_ids=sorted(self.eos),
            transformers=transformers.__version__,
            torch=str(torch.__version__),
            device=device,
        )
        self.embedding = None

    def generate(self, request):
        import torch

        q = self.module

        from ahd.inference.attention import Attention

        if "embed" in request:
            if self.embedding is None:
                from transformers import AutoModel, AutoTokenizer

                root = MODELS / "all-MiniLM-L6-v2"
                self.embedding = (
                    AutoTokenizer.from_pretrained(root, local_files_only=True),
                    AutoModel.from_pretrained(root, local_files_only=True).eval(),
                )
            tok, model = self.embedding
            x = tok(request["embed"], return_tensors="pt", truncation=True, max_length=256)
            with torch.inference_mode():
                v = model(**x).last_hidden_state.mean(dim=1)
            return dict(vector=torch.nn.functional.normalize(v, dim=1)[0].tolist())
        try:
            ids, labels, target = prepare(self.tokenizer, request)
        except ValueError as exc:
            raise PromptError(str(exc)) from exc
        policy = Policy(**request["policy"])
        generated = []
        cache = None
        torch.manual_seed(request["seed"])
        limit = self.limit
        check(request["temperature"] > 0 and request["max_tokens"] > 0, "generation limits")
        if len(ids) + request["max_tokens"] > limit:
            raise PromptError(
                f"context length {len(ids)} + {request['max_tokens']} exceeds {limit}"
            )
        with torch.inference_mode(), Attention(q, labels, target, policy) as hook:
            for start in range(0, len(ids), self.chunk):
                part = ids[start : start + self.chunk]
                if start + len(part) == len(ids):
                    hook.step(0, self.device)
                out = self.model(
                    input_ids=torch.tensor([part], device=self.device),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = out.past_key_values
            for i in range(request["max_tokens"]):
                token = torch.multinomial(
                    torch.softmax(out.logits[:, -1, :].float() / request["temperature"], dim=-1), 1
                )
                generated.append(token.item())
                if generated[-1] in self.eos or i + 1 == request["max_tokens"]:
                    break
                hook.step(i + 1, self.device)
                out = self.model(
                    input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1
                )
                cache = out.past_key_values
        evidence = {}
        if target:
            check(hook.layer_ids == self.full_ids * len(generated), "wrong layer/query coverage")
            # Move compact per-layer sums once per device, never full attention maps.
            w = hook.summary(len(generated), len(self.full_ids))
            p, mass, observed, new_mass = w.unbind(-1)
            expected = (
                policy.strength * p * mass / (mass + (policy.strength - 1) * p).clamp_min(1e-30)
            )
            err = float((observed - expected).abs().max())
            drift = float((new_mass - mass).abs().max())
            check(err < 0.01 and drift < 0.01 and float(p.max()) > 0, "attention invariant failed")
            evidence = dict(
                max_error=err,
                max_mass_drift=drift,
                first=w[0].mean(1).tolist(),
                last=w[-1].mean(1).tolist(),
                steps=len(generated),
                layers=len(self.full_ids),
                layer_ids=self.full_ids,
            )
        return dict(
            response=self.tokenizer.decode(generated, skip_special_tokens=True),
            input_tokens=len(ids),
            prompt_sha=digest(ids),
            output_tokens=len(generated),
            generated_ids=generated,
            target=target,
            region_tokens={k: labels.count(k) for k in set(labels) if k},
            truncated=generated[-1] not in self.eos,
            attention=evidence,
        )


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with contextlib.redirect_stdout(sys.stderr):
        model = Model(sys.argv[1], sys.argv[2])
    print(encode(model.info), flush=True)
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = model.generate(json.loads(line))
            print(encode(result), flush=True)
        except PromptError as exc:
            print(encode(dict(prompt_error=str(exc))), flush=True)
        except Exception:
            print(encode(dict(error=traceback.format_exc())), flush=True)
