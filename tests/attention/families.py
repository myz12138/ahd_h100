"""Use tiny initialized GQA models. No downloads or GPU allocation."""

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from ahd.contracts import Policy
from ahd.enhancement import Span, token_map
from ahd.inference.attention import Attention
from ahd.inference.local import attention_module, placement

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(123)
for kind in ("qwen3", "llama"):
    config = AutoConfig.for_model(
        kind,
        vocab_size=64,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        num_hidden_layers=4,
        head_dim=8,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    net = AutoModelForCausalLM.from_config(config).to(torch.bfloat16).eval()
    mapping = placement(config, 2)
    assert all(any(k.startswith(m + ".") for m in mapping) for k, _ in net.named_parameters())
    assert mapping["model.layers.1"] == 0 and mapping["model.layers.2"] == 1
    mod = attention_module(kind)
    old = mod.eager_attention_forward
    with torch.inference_mode():
        ids = torch.tensor([[1, 2, 3, 4]])
        plain = net(ids).logits
        with Attention(mod, ["task", "task", None, "interface"], "task", Policy(5, 2)) as hook:
            hook.step(0, "cpu")
            out = net(ids, use_cache=True)
            assert not torch.equal(plain[:, -1], out.logits[:, -1])
            torch.testing.assert_close(plain[:, :-1], out.logits[:, :-1], rtol=0, atol=0)
            hook.step(1, "cpu")
            net(torch.tensor([[6]]), past_key_values=out.past_key_values, use_cache=True)
            w = hook.summary(2, 4)
            assert tuple(w.shape) == (2, 4, 4, 4)
            p, m, a, b = w.unbind(-1)
            assert (a - 2 * p * m / (m + p)).abs().max() < 0.01 and (m - b).abs().max() < 0.01
    assert mod.eager_attention_forward is old
    print(kind, "BF16 prefill, decode and layer maps passed")
assert token_map(
    [{"content": " a "}, {"content": " b "}],
    "[a][b]",
    [(1, 2), (4, 5)],
    [Span(0, 0, 3, "task"), Span(1, 1, 2, "interface")],
) == ["task", "interface"]
