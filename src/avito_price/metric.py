from __future__ import annotations

import math
from collections import defaultdict

from .data import NONE, VERTICALS, Dialog


def counts(dialogs, preds):
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for d in dialogs:
        p = preds.get(d.chat_id, NONE)
        t = d.target if d.target is not None else NONE
        a = acc[d.vertical]
        a[0] += p != NONE
        a[1] += t != NONE
        a[2] += p != NONE and p == t
    return {v: tuple(a) for v, a in acc.items()}


def f1_from_counts(P, T, C):
    return float("nan") if P + T == 0 else 2 * C / (P + T)


def macro_f1(dialogs, preds):
    c = counts(dialogs, preds)
    per = {v: f1_from_counts(*c[v]) if v in c else float("nan") for v in VERTICALS}
    valid = [x for x in per.values() if not math.isnan(x)]
    per["macro"] = sum(valid) / len(valid) if valid else float("nan")
    return per
