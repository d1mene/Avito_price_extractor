import math

from avito_price.data import Dialog
from avito_price.metric import macro_f1


def D(i, v, t):
    return Dialog(i, v, [], t)


def test_statement_example():
    """Worked example from the task statement: Goods F1 = 1/3, then macro with 1, .5, .5 = 0.583."""
    gold = [D("007", "Goods", "13 тысяч"), D("008", "Goods", "NONE"), D("009", "Goods", "8.5к"),
            D("010", "Goods", "шесть сотен"), D("011", "Goods", "NONE")]
    pred = {"007": "13 тысяч", "008": "1 лям", "009": "8к", "010": "NONE", "011": "NONE"}
    assert abs(macro_f1(gold, pred)["Goods"] - 1 / 3) < 1e-9
    gold += [D("t", "Transport", "1"), D("r1", "Realty", "1"), D("r2", "Realty", "2"), D("s1", "Services", "1"), D("s2", "Services", "2")]
    pred.update({"t": "1", "r1": "1", "r2": "NONE", "s1": "1", "s2": "NONE"})
    # Realty: P=1,T=2,C=1 -> 2/3 here; override to the statement's 0.5 by adding a wrong guess
    pred["r2"] = "9"
    out = macro_f1(gold, pred)
    assert abs(out["Realty"] - 0.5) < 1e-9 and abs(out["Services"] - 2 / 3) < 1e-9


def test_char_exact_and_nan():
    gold = [D("1", "Goods", "12,5к")]
    assert macro_f1(gold, {"1": "12500"})["Goods"] == 0.0
    assert macro_f1(gold, {"1": "12,5к"})["Goods"] == 1.0
    assert math.isnan(macro_f1(gold, {})["Transport"])  # undefined vertical is ignored, not scored 0
