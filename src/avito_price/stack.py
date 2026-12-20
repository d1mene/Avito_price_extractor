import numpy as np
import pandas as pd

from .data import VERTICALS
from .decode import PROB_COLS


def _logit(p, eps=1e-5):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def build_features(frames, dialogs):
    base = frames[0][["key", "chat_id", "text", "value"]].copy()
    names = []
    for i, f in enumerate(frames):
        col = f"z{i}"
        aligned = base[["key"]].merge(f[["key", "prob"]], on="key", how="left")["prob"]
        if aligned.isna().any():
            raise ValueError("frames disagree on the candidate set")
        base[col] = _logit(aligned.values)
        names.append(col)
    base["zm"] = base[names].mean(axis=1)
    vert = {d.chat_id: d.vertical for d in dialogs}
    for v in VERTICALS:
        base[f"vert={v}"] = (base["chat_id"].map(vert) == v).astype(float)

    g = base.groupby("chat_id", sort=False)
    base["n_cands"] = g["zm"].transform("size")
    base["zm_max"] = g["zm"].transform("max")
    base["zm_rank"] = g["zm"].rank(ascending=False, method="first")
    srt = base.sort_values(["chat_id", "zm"], ascending=[True, False], kind="mergesort")
    second = srt.groupby("chat_id", sort=False)["zm"].apply(lambda s: s.iloc[1] if len(s) > 1 else -12.0)
    base["zm_2nd"] = base["chat_id"].map(second)
    is_best = base["zm_rank"] == 1
    base["gap_to_best"] = base["zm"] - base["zm_max"]
    base["gap_next"] = np.where(is_best, base["zm"] - base["zm_2nd"], base["zm"] - base["zm_max"])
    p = 1 / (1 + np.exp(-base["zm"]))
    base["n_p_gt_half"] = p.groupby(base["chat_id"]).transform(lambda s: (s > 0.5).sum())
    base["n_p_gt_2"] = p.groupby(base["chat_id"]).transform(lambda s: (s > 0.2).sum())
    base["p_sum"] = p.groupby(base["chat_id"]).transform("sum")
    best_val = base.loc[is_best].set_index("chat_id")["value"]
    bv = base["chat_id"].map(best_val)
    base["log_ratio_to_fav"] = np.log10(np.maximum(base["value"], 1e-9) / np.maximum(bv, 1e-9))
    base["val_rank"] = g["value"].rank(ascending=False, method="min")
    base["log_value"] = np.log10(np.maximum(base["value"], 1e-9))
    for c in names:
        base[c + "_rank"] = g[c].rank(ascending=False, method="first")
        base[c + "_gap"] = base[c] - g[c].transform("max")
    return base


FEATURE_EXCLUDE = {"key", "chat_id", "text"}


def feature_columns(df):
    return [c for c in df.columns if c not in FEATURE_EXCLUDE]


def to_prob_frame(df, prob):
    out = df[["key", "chat_id", "text", "value"]].copy()
    out["prob"] = np.asarray(prob, dtype=float)
    return out[PROB_COLS]


def dense_frame(dialogs):
    from .features import FeatureBuilder

    fb = FeatureBuilder(3)
    rows, cands = fb._rows(dialogs)
    df = pd.DataFrame([{k: v for k, v in r.items() if k in fb.dense_keys} for r in rows]).add_prefix("f_")
    df.insert(0, "key", [c.key for c in cands])
    return df


STAGE2_PARAMS = dict(objective="binary", n_estimators=500, learning_rate=0.02, num_leaves=15, min_child_samples=30,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=3.0, verbose=-1, n_jobs=1)


def assemble(frames, dialogs, dense=True):
    S = build_features(frames, dialogs)
    return S.merge(dense_frame(dialogs), on="key", how="left") if dense else S
