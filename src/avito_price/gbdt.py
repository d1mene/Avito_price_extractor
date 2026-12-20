import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .decode import probs_frame
from .features import FeatureBuilder

DEFAULT_PARAMS = dict(
    objective="binary", n_estimators=400, learning_rate=0.04, num_leaves=15, min_child_samples=10,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=2.0, verbose=-1, n_jobs=4,
)


class GBDTScorer:
    def __init__(self, params=None, min_count=3, seed=42):
        self.params = {**DEFAULT_PARAMS, **(params or {}), "random_state": seed}
        self.fb = FeatureBuilder(min_count)
        self.model = None

    def fit(self, dialogs):
        import lightgbm as lgb

        self.fb.fit(dialogs)
        X, y, _ = self.fb.transform(dialogs)
        self.model = lgb.LGBMClassifier(**self.params).fit(X, y)
        return self

    def predict(self, dialogs):
        X, _, cands = self.fb.transform(dialogs)
        p = self.model.predict_proba(X)[:, 1] if len(cands) else np.zeros(0)
        return probs_frame(cands, p)

    def importances(self, top=25):
        imp = pd.DataFrame({"feature": self.fb.feature_names, "gain": self.model.booster_.feature_importance("gain")})
        return imp.sort_values("gain", ascending=False).head(top).reset_index(drop=True)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


class GBDTRankerScorer(GBDTScorer):
    def __init__(self, params=None, min_count=3, seed=42):
        p = {"objective": "lambdarank", "n_estimators": 400, "learning_rate": 0.04, "num_leaves": 15, "min_child_samples": 10,
             "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.6, "reg_lambda": 2.0, "verbose": -1, "n_jobs": 4}
        super().__init__({**p, **(params or {})}, min_count, seed)
        self.params["objective"] = "lambdarank"

    def fit(self, dialogs):
        import lightgbm as lgb

        self.fb.fit(dialogs)
        X, y, cands = self.fb.transform(dialogs)
        sizes = [len(list(g)) for _, g in __import__("itertools").groupby(c.chat_id for c in cands)]
        self.model = lgb.LGBMRanker(**self.params).fit(X, y, group=sizes)
        return self

    def predict(self, dialogs):
        X, _, cands = self.fb.transform(dialogs)
        z = self.model.predict(X) if len(cands) else np.zeros(0)
        return probs_frame(cands, 1 / (1 + np.exp(-np.clip(z, -30, 30))))


def cross_val_scorer(make, dialogs, n_splits=5, seed=42):
    strat = [f"{d.vertical}|{d.has_price}" for d in dialogs]
    counts = pd.Series(strat).value_counts()
    strat = [s if counts[s] >= n_splits else "rare" for s in strat]
    parts = []
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(dialogs, strat):
        parts.append(make().fit([dialogs[i] for i in tr]).predict([dialogs[i] for i in te]))
    return pd.concat(parts, ignore_index=True)


def cross_val_probs(dialogs, n_splits=5, seed=42, **kw):
    return cross_val_scorer(lambda: GBDTScorer(seed=seed, **kw), dialogs, n_splits, seed)
