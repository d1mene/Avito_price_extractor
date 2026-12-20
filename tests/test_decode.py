import pandas as pd

from avito_price.data import Dialog
from avito_price.decode import best_per_dialog, decode, tune_thresholds


def frame(rows):
    return pd.DataFrame(rows, columns=["key", "chat_id", "text", "value", "prob"])


def test_argmax_tiebreak_and_threshold():
    p = frame([("a", "1", "10", 10.0, 0.7), ("b", "1", "12", 12.0, 0.7), ("c", "2", "5", 5.0, 0.3)])
    assert best_per_dialog(p).at["1", "text"] == "12"  # tie -> higher value
    ds = [Dialog("1", "Goods", [], "12"), Dialog("2", "Goods", [], "NONE"), Dialog("3", "Goods", [], "NONE")]
    out = decode(ds, p, 0.5)
    assert out == {"1": "12", "2": "NONE", "3": "NONE"}  # dialog without candidates -> NONE


def test_tuned_threshold_separates_classes():
    rows, ds = [], []
    for i in range(20):  # true prices score high, number-noise scores low
        ds.append(Dialog(f"p{i}", "Transport", [], "1"))
        rows.append((f"p{i}", f"p{i}", "1", 1.0, 0.8 + 0.005 * i))
        ds.append(Dialog(f"n{i}", "Transport", [], "NONE"))
        rows.append((f"n{i}", f"n{i}", "7", 7.0, 0.1 + 0.005 * i))
    tau = tune_thresholds(ds, frame(rows))["Transport"]
    assert 0.2 < tau <= 0.8
    out = decode(ds, frame(rows), {"Transport": tau})
    assert sum(v != "NONE" for v in out.values()) == 20
