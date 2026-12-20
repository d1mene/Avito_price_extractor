from __future__ import annotations

import re

from ..candidates import Candidate, seller_numbers
from ..data import Dialog

MARK_L, MARK_R = "[CAND]", "[/CAND]"
SPECIAL_TOKENS = [MARK_L, MARK_R]

_PLACEHOLDERS = [
    (re.compile(r"(?:\\+u[0-9A-Fa-f]{4})+"), "[эмодзи]"),
    (re.compile(r"<IMAGE>"), "[фото]"), (re.compile(r"<VOICE>"), "[голос]"),
    (re.compile(r"<URL(?:-#?\d+)?>"), "[ссылка]"), (re.compile(r"<PERSON_NAME(?:-#?\d+)?>"), "[имя]"),
    (re.compile(r"<ADDRESS[A-Z_]*(?:-#?\d+)?>"), "[адрес]"), (re.compile(r"<PHONE[A-Z_]*(?:-#?\d+)?>"), "[телефон]"),
    (re.compile(r"<[A-Za-z_]+(?:-#?\d+)?>"), "[данные]"),
]
_ROLE = {False: "Покупатель", True: "Продавец"}


def clean(s):
    for rx, rep in _PLACEHOLDERS:
        s = rx.sub(rep, s)
    return re.sub(r"\s+", " ", s).strip()


def _tail(s, n):
    return s if len(s) <= n else "…" + s[-n:]


def _head(s, n):
    return s if len(s) <= n else s[:n] + "…"


def mark_message(text, start, end, budget):
    left = _tail(clean(text[:start]), budget // 2)
    right = _head(clean(text[end:]), budget // 2)
    return f"{left} {MARK_L} {text[start:end]} {MARK_R} {right}".strip()


def _fmt(v):
    return f"{v:.0f}" if v >= 100 or float(v).is_integer() else f"{v:g}"


def build_pair(d, c, cands, ctx_before=4, ctx_after=1, ctx_chars=700):
    rank = 1 + sum(x.value > c.value for x in cands)
    sell_before = [v for (j, v) in seller_numbers(d) if j < c.msg_idx]
    meta = (f"{d.vertical} | цена: {_fmt(c.value)} | ранг по величине: {rank}/{len(cands)} | "
            f"последняя цена продавца: {_fmt(sell_before[-1]) if sell_before else 'нет'}")

    core = f"{_ROLE[d.messages[c.msg_idx].side]}: " + mark_message(d.messages[c.msg_idx].text, c.start, c.end, ctx_chars // 2)
    budget = max(ctx_chars - len(core), 120)
    before = []
    
    for m in reversed(d.messages[max(0, c.msg_idx - ctx_before): c.msg_idx]):
        piece = f"{_ROLE[m.side]}: {_tail(clean(m.text), 160)}"
        if len(piece) > budget:
            break
        before.append(piece)
        budget -= len(piece) + 1
    after = []
    for m in d.messages[c.msg_idx + 1: c.msg_idx + 1 + ctx_after]:
        piece = f"{_ROLE[m.side]}: {_head(clean(m.text), 120)}"
        if len(piece) > max(budget, 0) + 0 and after:
            break
        after.append(piece[: max(budget, 60)])
        budget -= len(piece) + 1
    return meta, " ".join(list(reversed(before)) + [core] + after)
