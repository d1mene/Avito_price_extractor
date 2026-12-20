"""Character n-gram linear scorer: a cheap, typo-robust second opinion next to GBDT.

The chats are full of slang and misspellings (тысч, тыщ, лям, т.р., 3.5млн.). Word features break on those;
char n-grams of the text *around* the number do not. Digits are collapsed to '0' so "12000 т" and "5 т" share shape.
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
    return re.sub(r"\d", "0", re.sub(r"<[A-Za-z_]+(?:-#?\d+)?>", " ", s.lower()))


class CharLRScorer:
    def __init__(self, C: float = 3.0, window: int = 28, seed: int = 42):
        self.C, self.window, self.seed = C, window, seed
        mk = lambda ng, mf: TfidfVectorizer(analyzer="char_wb", ngram_range=ng, min_df=3, sublinear_tf=True, max_features=mf)
        self.v_left, self.v_right, self.v_cand, self.v_ps = mk((2, 5), 150_000), mk((2, 5), 150_000), mk((1, 4), 20_000), mk((3, 5), 60_000)
        self.lr = LogisticRegression(C=C, max_iter=400, solver="liblinear", random_state=seed)

    def _rows(self, dialogs: list[Dialog]):
        L, R, Cd, PS, dense, cands = [], [], [], [], [], []
        for d in dialogs:
            cs = generate_candidates(d)
            if not cs:
                continue
            vals = sorted((c.value for c in cs), reverse=True)
            for c in cs:
                t = d.messages[c.msg_idx].text
                L.append(_norm(t[max(0, c.start - self.window): c.start]))
                R.append(_norm(t[c.end: c.end + self.window]))
                Cd.append(_norm(c.text))
                prev = next((m.text for m in reversed(d.messages[: c.msg_idx]) if m.side), "")
                PS.append(_norm(prev[-120:]))
                rank = vals.index(c.value)
                dense.append([d.vertical == v for v in VERTICALS] + [rank == 0, rank == 1, len(cs) == 1, len(cs) >= 4, c.kind == "word"])
                cands.append(c)
        return L, R, Cd, PS, np.array(dense, dtype=np.float32), cands

    def _X(self, parts, fit: bool):
        L, R, Cd, PS, dense, _ = parts
        f = (lambda v, x: v.fit_transform(x)) if fit else (lambda v, x: v.transform(x))
        return sp.hstack([f(self.v_left, L), f(self.v_right, R), f(self.v_cand, Cd), 0.5 * f(self.v_ps, PS), sp.csr_matrix(dense)]).tocsr()

    def fit(self, dialogs: list[Dialog]) -> "CharLRScorer":
        parts = self._rows(dialogs)
        tgt = {d.chat_id: d.target for d in dialogs}
        y = np.array([c.text == tgt[c.chat_id] for c in parts[5]], dtype=int)
        self.lr.fit(self._X(parts, True), y)
        return self

    def predict(self, dialogs: list[Dialog]) -> pd.DataFrame:
        parts = self._rows(dialogs)
        if not parts[5]:
            return probs_frame([], [])
        return probs_frame(parts[5], self.lr.predict_proba(self._X(parts, False))[:, 1])
