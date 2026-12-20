"""Turning candidate probabilities into answers, and tuning the NONE threshold per vertical.

Every model (GBDT, transformer, blends) emits the same table, one row per candidate:
    key, chat_id, text, value, prob
so decoding / tuning / ensembling are model-agnostic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .candidates import Candidate
from .data import NONE, VERTICALS, Dialog

PROB_COLS = ["key", "chat_id", "text", "value", "prob"]
DEFAULT_GRID = np.round(np.linspace(0.05, 0.95, 91), 3)


def probs_frame(cands: list[Candidate], probs) -> pd.DataFrame:
    return pd.DataFrame(
        {"key": [c.key for c in cands], "chat_id": [c.chat_id for c in cands], "text": [c.text for c in cands],
         "value": [c.value for c in cands], "prob": np.asarray(probs, dtype=float)},
        columns=PROB_COLS,
    )


def best_per_dialog(probs: pd.DataFrame) -> pd.DataFrame:
    """argmax over a dialog's candidates; ties -> larger value (the task wants the highest price)."""
    if probs.empty:
        return probs.set_index("chat_id")
    d = probs.sort_values(["chat_id", "prob", "value"], ascending=[True, False, False], kind="mergesort")
    return d.drop_duplicates("chat_id").set_index("chat_id")


def decode(dialogs: list[Dialog], probs: pd.DataFrame, thresholds: dict[str, float] | float = 0.5) -> dict[str, str]:
    best = best_per_dialog(probs)
    out = {}
    for d in dialogs:
        tau = thresholds if isinstance(thresholds, (int, float)) else thresholds.get(d.vertical, 0.5)
        out[d.chat_id] = best.at[d.chat_id, "text"] if d.chat_id in best.index and best.at[d.chat_id, "prob"] >= tau else NONE
    return out


def tune_thresholds(dialogs: list[Dialog], probs: pd.DataFrame, grid=DEFAULT_GRID, smooth: int = 5) -> dict[str, float]:
    """Per-vertical tau maximising F1. Macro-F1 is a mean of per-vertical F1s, so this is the exact optimum.

    The F1(tau) curve is box-smoothed before the argmax and ties resolve to the median, so a single lucky
    dialog on a small validation set cannot pick a knife-edge threshold.
    """
    best = best_per_dialog(probs)
    out: dict[str, float] = {}
    for v in VERTICALS:
        ds = [d for d in dialogs if d.vertical == v]
        if not ds:
            out[v] = 0.5
            continue
        p = np.array([best.at[d.chat_id, "prob"] if d.chat_id in best.index else -1.0 for d in ds])
        ok = np.array([d.chat_id in best.index and best.at[d.chat_id, "text"] == d.target for d in ds])
        T = sum(d.has_price for d in ds)
        f1 = []
        for tau in grid:
            m = p >= tau
            P, C = m.sum(), (m & ok).sum()
            f1.append(2 * C / (P + T) if P + T else 0.0)
        f1 = np.array(f1)
        if smooth > 1:
            f1 = np.convolve(np.pad(f1, smooth // 2, mode="edge"), np.ones(smooth) / smooth, mode="valid")
        out[v] = float(np.median(grid[f1 >= f1.max() - 1e-12]))
    return out
