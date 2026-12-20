from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..candidates import Candidate, generate_candidates
from ..data import Dialog
from .inputs import build_pair


@dataclass
class Group:
    """All candidates of one dialog: the unit of listwise training."""
    chat_id: str
    vertical: str
    cands: list[Candidate]
    text_a: list[str]
    text_b: list[str]
    labels: list[int] = field(default_factory=list)


def build_groups(dialogs: list[Dialog], ctx_before=4, ctx_after=1, ctx_chars=700) -> list[Group]:
    groups = []
    for d in dialogs:
        cands = generate_candidates(d)
        if not cands:  # nothing to score -> predicted NONE, no training signal either
            continue
        pairs = [build_pair(d, c, cands, ctx_before, ctx_after, ctx_chars) for c in cands]
        labels = [int(c.text == d.target) for c in cands] if d.target is not None else []
        groups.append(Group(d.chat_id, d.vertical, cands, [p[0] for p in pairs], [p[1] for p in pairs], labels))
    return groups


def subsample(g: Group, max_cands: int, rng: random.Random) -> list[int]:
    """Indices to train on: every positive plus random negatives up to the cap."""
    idx = list(range(len(g.cands)))
    if len(idx) <= max_cands:
        return idx
    pos = [i for i in idx if g.labels[i]]
    neg = [i for i in idx if not g.labels[i]]
    rng.shuffle(neg)
    return sorted(pos + neg[: max(max_cands - len(pos), 0)])
