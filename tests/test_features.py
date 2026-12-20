import numpy as np

from avito_price.data import Dialog, Message
from avito_price.features import FeatureBuilder


def make():
    return [
        Dialog("1", "Goods", [Message(False, "Привет, за 300 отдадите?"), Message(True, "Нет, 600"), Message(False, "Ну 350 максимум")], "350"),
        Dialog("2", "Goods", [Message(False, "Я приеду 31 декабря")], "NONE"),
        Dialog("3", "Realty", [Message(False, "Добрый день")], "NONE"),  # no candidates at all
    ] * 3


def test_labels_and_relational_features():
    ds = make()
    fb = FeatureBuilder(min_count=1).fit(ds)
    X, y, cands = fb.transform(ds[:1])
    names = fb.feature_names
    col = lambda n: X[:, names.index(n)].toarray().ravel()
    assert [c.text for c in cands] == ["300", "350"] and list(y) == [0.0, 1.0]
    assert list(col("is_max")) == [0.0, 1.0]
    assert list(col("rank_val")) == [1.0, 0.0]
    assert np.isclose(col("ratio_to_last_seller")[1], np.log10(350 / 600))  # buyer counter vs seller's 600


def test_no_candidates_and_unlabeled():
    ds = make()
    fb = FeatureBuilder(min_count=1).fit(ds)
    X, y, cands = fb.transform([ds[2]])
    assert X.shape[0] == 0 and cands == []
    test = [Dialog("t", "Goods", [Message(False, "за 500")])]  # target=None (test split)
    X, y, _ = fb.transform(test)
    assert y is None and X.shape[0] == 1


def test_vocabulary_is_fit_on_train_only():
    fb = FeatureBuilder(min_count=1).fit(make())
    unseen = [Dialog("u", "Goods", [Message(False, "зюзябра 500")])]
    X, _, _ = fb.transform(unseen)
    assert X.shape[1] == len(fb.feature_names)  # unseen tokens ignored, width unchanged
