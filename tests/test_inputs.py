from avito_price.candidates import generate_candidates
from avito_price.data import Dialog, Message
from avito_price.transformer.data import build_groups, subsample
from avito_price.transformer.inputs import MARK_L, MARK_R, build_pair, clean
import random


def dialog():
    return Dialog("1", "Transport", [
        Message(False, "Здравствуйте, <PERSON_NAME-#0>! За 300₽ отдадите?"),
        Message(True, "Нет, 600"),
        Message(False, "350 может? \\uD83D\\uDE06"),
        Message(True, "Ладно"),
    ], "350")


def test_markers_meta_and_placeholders():
    d = dialog()
    cands = generate_candidates(d)
    assert [c.text for c in cands] == ["300₽", "350"]
    meta, ctx = build_pair(d, cands[1], cands)
    assert f"{MARK_L} 350 {MARK_R}" in ctx and ctx.count(MARK_L) == 1
    assert "ранг по величине: 1/2" in meta and "последняя цена продавца: 600" in meta
    assert "[имя]" in ctx and "PERSON_NAME" not in ctx
    assert "[эмодзи]" in ctx and "uD83D" not in ctx
    assert "Продавец: Нет, 600" in ctx and "Продавец: Ладно" in ctx


def test_long_message_is_cropped_around_span():
    d = Dialog("2", "Goods", [Message(False, "слово " * 400 + "за 500 отдадите? " + "хвост " * 400)], "500")
    c = generate_candidates(d)
    meta, ctx = build_pair(d, c[0], c, ctx_chars=300)
    assert f"{MARK_L} 500 {MARK_R}" in ctx and len(ctx) < 600


def test_groups_and_labels_and_subsample():
    gs = build_groups([dialog(), Dialog("9", "Goods", [Message(False, "привет")], "NONE")])
    assert len(gs) == 1
    assert gs[0].labels == [0, 1]
    rng = random.Random(0)
    big = gs[0]
    big.cands = big.cands + big.cands[:1] * 30; big.labels = [0] * 31 + [1]
    idx = subsample(big, 6, rng)
    assert len(idx) == 6 and 31 in idx


def test_clean():
    assert clean("<IMAGE>  <URL-#3>\nпривет") == "[фото] [ссылка] привет"
