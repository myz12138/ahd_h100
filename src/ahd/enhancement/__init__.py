import ast
import random
from dataclasses import dataclass

from ahd.contracts import Policy, check, digest

REGIONS = ("parent_code", "parent_description", "task", "evolution", "reflection", "interface")


def identity(code):
    tree = ast.parse(code)
    check(tree.body, "empty parent code")
    return digest(ast.dump(tree, include_attributes=False))


class SelectionStop(Exception):
    """The original distribution did not yield a valid disjoint batch."""


def select(draw, sizes, attempts=1000):
    """Redraw the entire batch from the unmodified native sampler."""
    signatures = {}

    def signature(code):
        if code not in signatures:
            signatures[code] = identity(code)
        return signatures[code]

    for rejected in range(attempts):
        groups = draw()
        if groups is None:
            raise SelectionStop("native selection failed")
        check(tuple(map(len, groups)) == tuple(sizes), "wrong parent arity")
        flat = [item for group in groups for item in group]
        if (
            len({uid for uid, code in flat})
            == len({signature(code) for uid, code in flat})
            == len(flat)
        ):
            return groups, rejected
    raise SelectionStop(f"no disjoint batch after {attempts} draws")


@dataclass(frozen=True)
class Span:
    message: int
    start: int
    end: int
    region: str


def token_map(messages, rendered, offsets, spans):
    """Assign only tokens wholly inside one field. Never label chat separators."""
    starts = []
    cursor = 0
    for msg in messages:
        content = msg["content"]
        # Llama chat templates strip leading/trailing whitespace. Keep
        # original message offsets, clipping only the characters actually removed.
        raw = content
        if rendered.find(content, cursor) < 0:
            content = raw.strip()
        pos = rendered.index(content, cursor)
        starts.append((pos - raw.index(content), pos, pos + len(content)))
        cursor = pos + len(content)
    labels = [None] * len(rendered)
    for s in spans:
        check(s.region in REGIONS and 0 <= s.message < len(messages), "invalid field")
        check(0 <= s.start < s.end <= len(messages[s.message]["content"]), "out of range")
        offset, lo, hi = starts[s.message]
        a, b = max(lo, offset + s.start), min(hi, offset + s.end)
        check(a < b, "template removed a field")
        check(not any(labels[a:b]), "overlapping prompt fields")
        labels[a:b] = [s.region] * (b - a)
    result = []
    for a, b in offsets:
        check(0 <= a <= b <= len(rendered), "token offset")
        fields = set(labels[a:b])
        result.append(fields.pop() if len(fields) == 1 and rendered[a:b].strip() else None)
    return result


def targets(labels, policy: Policy, seed):
    if policy.branches == 1:
        return [None]
    if policy.branches == 5:
        if policy.groups == 1:
            # RefineEvo starts with an empty experience pool. Prefer retrieved
            # reflections as soon as they have tokens in the actual prompt.
            fifth = "reflection" if "reflection" in labels else "parent_description"
        else:
            fifth = "parent_description" if "parent_description" in labels else "reflection"
        fixed = ["parent_code", "task", "evolution", "interface", fifth]
        check(set(fixed).issubset(labels), "missing five-way focus field")
        return fixed
    eligible = [name for name in REGIONS if name in labels]
    check(len(eligible) >= policy.branches, f"not enough independent fields: {eligible}")
    return random.Random(seed).sample(eligible, policy.branches)
