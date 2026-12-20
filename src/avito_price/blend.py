"""Blend candidate probabilities from several runs (GBDT, transformer seeds, ...) in logit space."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Dialog


def load_probs(run_dir: str | Path, split: str) -> pd.DataFrame:
    return pd.read_csv(Path(run_dir) / f"{split}_probs.csv", dtype={"chat_id": str, "key": str})


def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def blend(frames: list[pd.DataFrame], weights) -> pd.DataFrame:
    base = frames[0][["key", "chat_id", "text", "value"]].copy()
    z = np.zeros(len(base))
    for f, w in zip(frames, weights):
        aligned = base[["key"]].merge(f[["key", "prob"]], on="key", how="left")["prob"]
        if aligned.isna().any():
            raise ValueError("runs disagree on the candidate set (different candidate generator version?)")
        z += w * _logit(aligned.values)
    base["prob"] = 1.0 / (1.0 + np.exp(-z))
    return base


def _simplex(k: int, step: float):
    n = round(1 / step)
    for c in itertools.product(range(n + 1), repeat=k - 1):
        if sum(c) <= n:
            yield [*(x * step for x in c), (n - sum(c)) * step]


def fit_weights(dialogs: list[Dialog], frames: list[pd.DataFrame], step: float = 0.1) -> list[float]:
    """Weights minimising candidate-level log-loss on val. Log-loss (not tuned-F1) on purpose: it is smooth
    and does not overfit a 3-4k-dialog validation set the way a threshold-dependent metric does."""
    if len(frames) == 1:
        return [1.0]
    tgt = {d.chat_id: d.target for d in dialogs}
    y = np.array([float(t == tgt.get(c)) for t, c in zip(frames[0]["text"], frames[0]["chat_id"])])
    best_w, best = None, float("inf")
    for w in _simplex(len(frames), step):
        p = np.clip(blend(frames, w)["prob"].values, 1e-6, 1 - 1e-6)
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if ll < best:
            best_w, best = w, ll
    return list(best_w)
