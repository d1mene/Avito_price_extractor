"""Word n-gram logistic regression over the *dialog* around the number (message, previous/next seller turn).

Complements the char model (local, typo-robust) with turn-level lexical context such as the seller's
reaction ("дорого", "нет", "согласен") and the question the number answers ("сколько стоит?").
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .candidates import generate_candidates
from .data import VERTICALS, Dialog
from .decode import probs_frame


def _norm(s: str) -> str:
    s = re.sub(r"<([A-Za-z_]+)(?:-#?\d+)?>", lambda m: " zz" + m.group(1).lower() + " ", s.lower())
    return re.sub(r"\d", "0", s)


class WordLRScorer:
    def __init__(self, C: float = 2.0, seed: int = 42):
        mk = lambda ng, mf: TfidfVectorizer(ngram_range=ng, min_df=3, sublinear_tf=True, max_features=mf, token_pattern=r"(?u)\b\w+\b")
        self.vecs = {"msg": mk((1, 2), 200_000), "near": mk((1, 3), 150_000), "ps": mk((1, 2), 80_000),
                     "ns": mk((1, 2), 60_000), "pb": mk((1, 2), 60_000)}
        self.lr = LogisticRegression(C=C, max_iter=400, solver="liblinear", random_state=seed)

    def _rows(self, dialogs: list[Dialog]):
        T = {k: [] for k in self.vecs}
        dense, cands = [], []
        for d in dialogs:
            cs = generate_candidates(d)
            if not cs:
                continue
            vals = sorted((c.value for c in cs), reverse=True)
            for c in cs:
                t = d.messages[c.msg_idx].text
                T["msg"].append(_norm(t[: c.start] + " zznum " + t[c.end:]))
                toks = re.findall(r"\w+", _norm(t[: c.start]))[-5:] + ["zznum"] + re.findall(r"\w+", _norm(t[c.end:]))[:5]
                T["near"].append(" ".join(toks))
                T["ps"].append(_norm(next((m.text for m in reversed(d.messages[: c.msg_idx]) if m.side), "")[-200:]))
                T["ns"].append(_norm(next((m.text for m in d.messages[c.msg_idx + 1:] if m.side), "")[:200]))
                T["pb"].append(_norm(next((m.text for m in reversed(d.messages[: c.msg_idx]) if not m.side), "")[-150:]))
                rank = vals.index(c.value)
                dense.append([d.vertical == v for v in VERTICALS] + [rank == 0, rank == 1, len(cs) == 1, len(cs) >= 4, c.kind == "word", c.unit != ""])
                cands.append(c)
        return T, np.array(dense, dtype=np.float32), cands

    def _X(self, T, dense, fit: bool):
        mats = [(v.fit_transform if fit else v.transform)(T[k]) for k, v in self.vecs.items()]
        return sp.hstack(mats + [sp.csr_matrix(dense)]).tocsr()

    def fit(self, dialogs: list[Dialog]) -> "WordLRScorer":
        T, dense, cands = self._rows(dialogs)
        tgt = {d.chat_id: d.target for d in dialogs}
        self.lr.fit(self._X(T, dense, True), np.array([c.text == tgt[c.chat_id] for c in cands], dtype=int))
        return self

    def predict(self, dialogs: list[Dialog]) -> pd.DataFrame:
        T, dense, cands = self._rows(dialogs)
        if not cands:
            return probs_frame([], [])
        return probs_frame(cands, self.lr.predict_proba(self._X(T, dense, False))[:, 1])
