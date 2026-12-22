import math

import torch

from ahd.contracts import check


def adjust(weights, selected, eligible, strength):
    """Last prediction row only. Masks broadcast across all heads."""
    if strength == 1:
        return weights
    w = weights.float()
    mass = (w * eligible).sum(-1, keepdim=True)
    chosen = (w * selected).sum(-1, keepdim=True)
    denom = mass + (strength - 1) * chosen
    scale = torch.where(denom > 0, mass / denom.clamp_min(1e-38), 1.0)
    return torch.where(eligible, w * (1 + (strength - 1) * selected) * scale, w).to(weights.dtype)


class Attention:
    """One serial model worker per process. Restore upstream on exit."""

    def __init__(self, module, labels, target, policy):
        self.module, self.original = module, module.eager_attention_forward
        self.labels, self.target, self.policy = labels, target, policy
        check(target is None or target in labels, "empty target")
        self.rows = []
        self.layer_ids = []
        self.active = False
        self.masks = {}

    def __enter__(self):
        self.module.eager_attention_forward = self.forward
        return self

    def __exit__(self, *exc):
        self.module.eager_attention_forward = self.original

    def step(self, generated, device):
        self.active = self.target is not None
        self.length = len(self.labels) + generated

    def masks_for(self, device):
        # Allocate on each shard only once per block, not on every generated token.
        if device not in self.masks or self.masks[device][0].numel() < self.length:
            padding = [False] * (self.length - len(self.labels) + 2048)
            selected = torch.tensor(
                [x == self.target for x in self.labels] + padding, device=device
            )
            eligible = (
                torch.ones_like(selected)
                if self.policy.scope == "visible"
                else torch.tensor([x is not None for x in self.labels] + padding, device=device)
            )
            self.masks[device] = (selected, eligible)
        selected, eligible = self.masks[device]
        return selected[: self.length], eligible[: self.length]

    def summary(self, steps, layers):
        groups = {}
        for row in self.rows:
            groups.setdefault(row.device, []).append(row)
        return torch.cat(
            [
                torch.stack(rows).view(steps, -1, rows[0].shape[-2], 4).cpu()
                for rows in groups.values()
            ],
            dim=1,
        ).view(steps, layers, -1, 4)

    def forward(self, module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        out, w = self.original(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
        if not self.active:
            return out, w
        selected, eligible = self.masks_for(query.device)
        check(key.shape[-2] == self.length, "truncated or misaligned cache")
        before = w[:, :, -1, :]
        if self.policy.scope == "visible" and self.policy.strength != 1:
            # Recompute only the last Q. Apply bias to visible K before the FP32 softmax.
            keys = self.module.repeat_kv(key, module.num_key_value_groups)
            scores = torch.matmul(query[:, :, -1:, :], keys.transpose(2, 3)) * scaling
            if attention_mask is not None:
                scores = scores + attention_mask[:, :, -1:, : key.shape[-2]]
            logits = scores.squeeze(-2).float()
            # Use identical pre-bias QK for both measurements (BF16 full prefill
            # and a one-row GEMM need not round to the same logits).
            before = logits.softmax(-1).to(before.dtype)
            after = (
                (logits + selected * math.log(self.policy.strength)).softmax(-1).to(before.dtype)
            )
        else:
            after = adjust(before, selected, eligible, self.policy.strength)
        self.layer_ids.append(module.layer_idx)
        self.rows.append(
            torch.stack(
                [
                    (t.float() * mask).sum(-1)
                    for t in (before, after)
                    for mask in (selected, eligible)
                ],
                dim=-1,
            )
        )
        if self.policy.strength != 1:
            values = self.module.repeat_kv(value, module.num_key_value_groups)
            # Only this last row is used for prediction. Don't clone the prefill matrix.
            w[:, :, -1, :] = after
            out[:, -1:, :, :] = torch.matmul(after.unsqueeze(-2), values).transpose(1, 2)
        return out, w
