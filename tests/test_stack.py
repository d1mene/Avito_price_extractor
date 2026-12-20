import numpy as np
import pandas as pd

from avito_price.data import Dialog
from avito_price.stack import build_features, feature_columns


def frame(rows):
    return pd.DataFrame(rows, columns=["key", "chat_id", "text", "value", "prob"])


def test_dialog_level_features():
    ds = [Dialog("1", "Goods", [], "10"), Dialog("2", "Services", [], "NONE")]
    a = frame([("a", "1", "10", 10.0, 0.9), ("b", "1", "20", 20.0, 0.3), ("c", "2", "5", 5.0, 0.2)])
    b = frame([("a", "1", "10", 10.0, 0.8), ("b", "1", "20", 20.0, 0.4), ("c", "2", "5", 5.0, 0.1)])
    S = build_features([a, b], ds).set_index("key")
    assert S.loc["a", "zm_rank"] == 1 and S.loc["b", "zm_rank"] == 2
    assert S.loc["a", "gap_to_best"] == 0 and S.loc["b", "gap_to_best"] < 0
    assert S.loc["a", "gap_next"] > 0 > S.loc["b", "gap_next"]  # favourite leads; runner-up trails
    assert S.loc["b", "log_ratio_to_fav"] > 0 > S.loc["a", "log_ratio_to_fav"] or S.loc["a", "log_ratio_to_fav"] == 0
    assert S.loc["c", "vert=Services"] == 1 and S.loc["c", "n_cands"] == 1
    assert not {"key", "chat_id", "text"} & set(feature_columns(S.reset_index()))
    assert np.isfinite(S[feature_columns(S.reset_index())].to_numpy(dtype=float)).all()


def test_misaligned_frames_raise():
    ds = [Dialog("1", "Goods", [], "10")]
    a = frame([("a", "1", "10", 10.0, 0.9)])
    b = frame([("zzz", "1", "10", 10.0, 0.9)])
    try:
        build_features([a, b], ds)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
