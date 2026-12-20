"""Hand-crafted + sparse lexical features for candidate-level gradient boosting.

For each candidate we describe (a) the number itself, (b) its place in the dialog relative to the other
candidates ("is this the maximum the buyer named?"), (c) the seller's numbers around it ("is the buyer just
quoting the seller's price?"), and (d) the words around it (sparse bag-of-contexts, fitted on train only).
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction import DictVectorizer

from .candidates import Candidate, generate_candidates, seller_numbers
from .data import VERTICALS, Dialog

_TOK = re.compile(r"[а-яё]+|[a-z]+|\d+|[^\w\s]", re.IGNORECASE)
_MONTH = re.compile(r"^(январ|феврал|март|апрел|мая|июн|июл|август|сентяб|октяб|нояб|декаб)")
_OFFER = re.compile(r"(за|отда|возьм|заберу|готов|макс|до|предлаг|давайт|торг|скид|уступ|сбав|снизь|устро)")
_UNITS = ("", "k", "thousand", "million", "rub", "usd", "eur")


def _toks(s: str) -> list[str]:
    return _TOK.findall(s.lower())


def _stem(w: str) -> str:
    return w[:5] if w.isalpha() and len(w) > 5 else w


def _ratio(a: float, b: float) -> float:
    return math.log10(a / b) if a > 0 and b and b > 0 else float("nan")


class FeatureBuilder:
    def __init__(self, min_count: int = 3):
        self.min_count = min_count
        self.dv = DictVectorizer(sparse=True)
        self.dense_keys: set[str] = set()

    # ---- row construction -------------------------------------------------------------------
    def _rows(self, dialogs: list[Dialog]):
        rows, cands_all = [], []
        for d in dialogs:
            cands = generate_candidates(d)
            if not cands:
                continue
            sell = seller_numbers(d)
            vals = [c.value for c in cands]
            order_by_val = sorted(range(len(cands)), key=lambda i: -vals[i])
            rank_val = {i: r for r, i in enumerate(order_by_val)}
            n_buyer = sum(not m.side for m in d.messages)
            for i, c in enumerate(cands):
                rows.append(self._row(d, c, i, cands, rank_val[i], sell, n_buyer))
                cands_all.append(c)
        return rows, cands_all

    def _row(self, d: Dialog, c: Candidate, i: int, cands, rank_val: int, sell, n_buyer: int) -> dict:
        msg = d.messages[c.msg_idx].text
        left, right = _toks(msg[: c.start]), _toks(msg[c.end:])
        n = len(cands)
        suffix = c.text[len(c.core):] if c.kind == "digit" else ""
        sv_before = [v for (j, v) in sell if j < c.msg_idx]
        last_sell = sv_before[-1] if sv_before else float("nan")
        sv_all = [v for _, v in sell]
        f: dict[str, float] = {
            # the number itself
            "log_value": math.log10(c.value) if c.value > 0 else -1.0,
            "is_word": float(c.kind == "word"),
            "n_digits": float(len(re.sub(r"\D", "", c.core))) if c.core else 0.0,
            "grouped": float(bool(re.search(r"\d[ .]\d{3}", c.core))),
            "decimal": float(bool(re.search(r"[.,]\d{1,2}$", c.core)) and not re.search(r"\d[.]\d{3}", c.core)),
            "attached_letter": float(bool(re.match(r"[a-zа-яё]", msg[c.end:c.end + 1], re.I))),
            "has_unit": float(c.unit != ""),
            "month_next": float(bool(right and _MONTH.match(right[0]))),
            "offer_cue_left": float(bool(_OFFER.search(" ".join(left[-3:])))),
            "question_in_msg": float("?" in msg),
            # position
            "msg_idx": float(c.msg_idx),
            "msg_from_end": float(len(d.messages) - 1 - c.msg_idx),
            "msg_rel": c.msg_idx / max(len(d.messages) - 1, 1),
            "n_msgs": float(len(d.messages)),
            "n_buyer_msgs": float(n_buyer),
            "msg_len": float(len(msg)),
            "start_rel": c.start / max(len(msg), 1),
            # relation to the other candidates
            "n_cands": float(n),
            "n_distinct_vals": float(len({x.value for x in cands})),
            "rank_val": float(rank_val),
            "is_max": float(rank_val == 0),
            "rank_order": float(i),
            "rank_order_from_end": float(n - 1 - i),
            "ratio_to_max": _ratio(c.value, max(x.value for x in cands)),
            "ratio_to_min": _ratio(c.value, min(x.value for x in cands)),
            "n_same_text": float(sum(x.text == c.text for x in cands)),
            # relation to the seller's numbers
            "n_seller_nums": float(len(sv_all)),
            "last_seller_before": math.log10(last_sell) if last_sell == last_sell and last_sell > 0 else float("nan"),
            "ratio_to_last_seller": _ratio(c.value, last_sell) if last_sell == last_sell else float("nan"),
            "equals_seller_num": float(any(abs(v - c.value) < 1e-9 for v in sv_all)),
            "ratio_to_max_seller": _ratio(c.value, max(sv_all)) if sv_all else float("nan"),
            # span-variant style: the annotators' unit/dot inclusion is the main source of "right number, wrong string"
            "suffix_len": float(len(suffix)),
            "suffix_spaced": float(suffix[:1].isspace()),
            "suffix_single_letter": float(bool(re.fullmatch(r"\s?[ктkм]", suffix.lower()))),
            "ends_with_dot": float(c.text.endswith(".")),
            "n_variants_same_start": float(sum(x.msg_idx == c.msg_idx and x.start == c.start for x in cands)),
            "is_longest_variant": float(all(len(x.text) <= len(c.text) for x in cands if x.msg_idx == c.msg_idx and x.start == c.start)),
            "n_same_value": float(sum(abs(x.value - c.value) < 1e-9 for x in cands)),
            "msg_only_cand": float(len(msg.strip().rstrip(".!?")) == len(c.text.rstrip("."))),
            "prev_side_seller": float(c.msg_idx > 0 and d.messages[c.msg_idx - 1].side),
        }
        for v in VERTICALS:
            f[f"vert={v}"] = float(d.vertical == v)
        for u in _UNITS:
            f[f"unit={u or 'none'}"] = float(c.unit == u)
        self.dense_keys.update(f)
        # sparse lexical context
        if suffix:
            f[f"SUF={suffix.lower().strip()}"] = 1.0
        for k, t in enumerate(reversed(left[-3:])):
            f[f"L{k + 1}={t}"] = 1.0
        for k, t in enumerate(right[:3]):
            f[f"R{k + 1}={t}"] = 1.0
        if len(left) >= 2:
            f[f"L12={left[-2]}_{left[-1]}"] = 1.0
        for t in {_stem(t) for t in _toks(msg[: c.start] + " " + msg[c.end:])[:40]}:
            f[f"M={t}"] = 1.0
        prev_s = next((m.text for m in reversed(d.messages[: c.msg_idx]) if m.side), "")
        for t in {_stem(t) for t in _toks(prev_s)[:30]}:
            f[f"PS={t}"] = 1.0
        next_s = next((m.text for m in d.messages[c.msg_idx + 1:] if m.side), "")
        for t in {_stem(t) for t in _toks(next_s)[:20]}:
            f[f"NS={t}"] = 1.0
        return f

    # ---- sklearn-style API ------------------------------------------------------------------
    def fit(self, dialogs: list[Dialog]) -> "FeatureBuilder":
        rows, _ = self._rows(dialogs)
        cnt = Counter(k for r in rows for k in r if k not in self.dense_keys)
        keep = {k for k, n in cnt.items() if n >= self.min_count}
        self.dv.fit([{k: v for k, v in r.items() if k in self.dense_keys or k in keep} for r in rows])
        return self

    def transform(self, dialogs: list[Dialog]):
        """-> (X csr, y or None, candidates). y[i] = 1 iff candidate text == dialog target."""
        rows, cands = self._rows(dialogs)
        if not rows:
            return sp.csr_matrix((0, len(self.dv.feature_names_))), np.zeros(0), []
        X = self.dv.transform(rows).tocsr().astype(np.float32)
        tgt = {d.chat_id: d.target for d in dialogs}
        y = None if all(t is None for t in tgt.values()) else np.array([float(c.text == tgt[c.chat_id]) for c in cands])
        return X, y, cands

    @property
    def feature_names(self) -> list[str]:
        return list(self.dv.feature_names_)
