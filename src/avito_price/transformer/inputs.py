"""Turn (dialog, candidate) into a text pair for a cross-encoder. No torch needed.

text_a  (meta):    "Transport | цена: 350 | ранг по величине: 2/3 | последняя цена продавца: 600"
text_b  (context): "Продавец: ... Покупатель: ... [CAND] 350 [/CAND] может? Продавец: ..."

* The candidate is wrapped in marker tokens so one dialog with 3 numbers yields 3 distinct inputs, and
  the model pools the hidden state at the opening marker (entity-marker pooling).
* A canonical numeric value and the seller's last number are spelled out in text_a: encoders are poor at
  parsing "1,8 млн" vs "1 800 000" or comparing magnitudes on their own.
* Placeholders like <PERSON_NAME-#0> become [имя] etc. so they tokenize into something meaningful.
"""
from __future__ import annotations

import re

from ..candidates import Candidate, seller_numbers
from ..data import Dialog

MARK_L, MARK_R = "[CAND]", "[/CAND]"
SPECIAL_TOKENS = [MARK_L, MARK_R]

_PLACEHOLDERS = [
    (re.compile(r"(?:\\+u[0-9A-Fa-f]{4})+"), "[эмодзи]"),  # literal \uD83D\uDE06 escapes in the raw data
    (re.compile(r"<IMAGE>"), "[фото]"), (re.compile(r"<VOICE>"), "[голос]"),
    (re.compile(r"<URL(?:-#?\d+)?>"), "[ссылка]"), (re.compile(r"<PERSON_NAME(?:-#?\d+)?>"), "[имя]"),
    (re.compile(r"<ADDRESS[A-Z_]*(?:-#?\d+)?>"), "[адрес]"), (re.compile(r"<PHONE[A-Z_]*(?:-#?\d+)?>"), "[телефон]"),
    (re.compile(r"<[A-Za-z_]+(?:-#?\d+)?>"), "[данные]"),
]
_ROLE = {False: "Покупатель", True: "Продавец"}


def clean(s: str) -> str:
    for rx, rep in _PLACEHOLDERS:
        s = rx.sub(rep, s)
    return re.sub(r"\s+", " ", s).strip()


def _tail(s: str, n: int) -> str:
    return s if len(s) <= n else "…" + s[-n:]


def _head(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n] + "…"


def mark_message(text: str, start: int, end: int, budget: int) -> str:
    """Insert markers around [start:end) *before* cleaning, then crop symmetrically around the span."""
    left = _tail(clean(text[:start]), budget // 2)
    right = _head(clean(text[end:]), budget // 2)
    return f"{left} {MARK_L} {text[start:end]} {MARK_R} {right}".strip()


def _fmt(v: float) -> str:
    return f"{v:.0f}" if v >= 100 or float(v).is_integer() else f"{v:g}"


def build_pair(d: Dialog, c: Candidate, cands: list[Candidate], ctx_before=4, ctx_after=1, ctx_chars=700) -> tuple[str, str]:
    rank = 1 + sum(x.value > c.value for x in cands)
    sell_before = [v for (j, v) in seller_numbers(d) if j < c.msg_idx]
    meta = (f"{d.vertical} | цена: {_fmt(c.value)} | ранг по величине: {rank}/{len(cands)} | "
            f"последняя цена продавца: {_fmt(sell_before[-1]) if sell_before else 'нет'}")

    core = f"{_ROLE[d.messages[c.msg_idx].side]}: " + mark_message(d.messages[c.msg_idx].text, c.start, c.end, ctx_chars // 2)
    budget = max(ctx_chars - len(core), 120)
    before: list[str] = []
    for m in reversed(d.messages[max(0, c.msg_idx - ctx_before): c.msg_idx]):  # nearest first
        piece = f"{_ROLE[m.side]}: {_tail(clean(m.text), 160)}"
        if len(piece) > budget:
            break
        before.append(piece)
        budget -= len(piece) + 1
    after: list[str] = []
    for m in d.messages[c.msg_idx + 1: c.msg_idx + 1 + ctx_after]:
        piece = f"{_ROLE[m.side]}: {_head(clean(m.text), 120)}"
        if len(piece) > max(budget, 0) + 0 and after:
            break
        after.append(piece[: max(budget, 60)])
        budget -= len(piece) + 1
    return meta, " ".join(list(reversed(before)) + [core] + after)
