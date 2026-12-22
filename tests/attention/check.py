"""Exercise the actual installed Qwen3 eager implementation and KV cache on CPU."""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3 import modeling_qwen3 as q

from ahd.contracts import Policy
from ahd.enhancement import Span, token_map
from ahd.inference.attention import Attention

torch.manual_seed(2)
torch.set_num_threads(1)
cfg = Qwen3Config(
    vocab_size=64,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=64,
    num_hidden_layers=2,
    head_dim=8,
    attn_implementation="eager",
)
model = Qwen3ForCausalLM(cfg).eval()
orig = q.eager_attention_forward
ids = torch.tensor([[1, 2, 3, 4]])
labels = ["task", None, "interface", "task"]
with torch.inference_mode():
    base = model(ids).logits
    for scope in ("visible", "prompt"):
        for strength in (1.0, 2.0, 4.0):
            with Attention(q, labels, "task", Policy(3, strength, scope)) as h:
                h.step(0, "cpu")
                out = model(ids, use_cache=True)
                if strength == 1:
                    torch.testing.assert_close(out.logits, base, rtol=0, atol=0)
                else:
                    assert not torch.equal(out.logits[:, -1], base[:, -1])
                torch.testing.assert_close(out.logits[:, :-1], base[:, :-1], rtol=0, atol=0)
                h.step(1, "cpu")
                model(torch.tensor([[5]]), past_key_values=out.past_key_values, use_cache=True)
                assert len(h.rows) == 4
                p, m, a, b = torch.stack(h.rows).unbind(-1)
                torch.testing.assert_close(a, p * strength * m / (m + (strength - 1) * p))
                torch.testing.assert_close(m, b)
            assert q.eager_attention_forward is orig
assert token_map(
    [dict(content="abcd")],
    "<abcd>",
    [(0, 1), (1, 2), (2, 4), (4, 5)],
    [Span(0, 0, 2, "task"), Span(0, 2, 4, "interface")],
) == [None, "task", None, "interface"]
print("Qwen3 CPU eager, prefill, KV, grouped heads, two scopes and identity: PASS")
