"""Error taxonomy: where do the remaining points go? Drives the next modelling decision."""
from __future__ import annotations

import pandas as pd

from .candidates import extract_spans
from .data import NONE, Dialog
from .decode import best_per_dialog, probs_frame  # noqa: F401


def _value(s: str) -> float | None:
    sp = extract_spans(s)
    return sp[0].value if sp else None


def error_table(dialogs: list[Dialog], preds: dict[str, str], probs: pd.DataFrame) -> pd.DataFrame:
    best = best_per_dialog(probs)
    by_chat = probs.groupby("chat_id")["text"].apply(set).to_dict() if len(probs) else {}
    rows = []
    for d in dialogs:
        p, g = preds.get(d.chat_id, NONE), d.target
        if g == NONE and p == NONE:
            cat = "tn"
        elif g == NONE:
            unit = best.at[d.chat_id, "text"] if d.chat_id in best.index else ""
            sp = extract_spans(unit)
            cat = "fp_word_number" if sp and sp[0].kind == "word" else ("fp_number_with_unit" if sp and sp[0].unit else "fp_bare_number")
        elif p == NONE:
            cat = "miss_below_threshold" if g in by_chat.get(d.chat_id, set()) else "miss_no_candidate"
        elif p == g:
            cat = "tp"
        else:
            vp, vg = _value(p), _value(g)
            cat = "wrong_same_value_other_format" if vp == vg else ("wrong_too_high" if (vp or 0) > (vg or 0) else "wrong_too_low")
        rows.append({"chat_id": d.chat_id, "vertical": d.vertical, "gold": g, "pred": p, "category": cat,
                     "prob": float(best.at[d.chat_id, "prob"]) if d.chat_id in best.index else float("nan"),
                     "buyer_text": " | ".join(m.text.replace("\n", " ")[:90] for m in d.messages if not m.side)[:240]})
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    return table.pivot_table(index="category", columns="vertical", values="chat_id", aggfunc="count", fill_value=0, margins=True)
