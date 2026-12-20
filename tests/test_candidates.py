import pytest

from avito_price.candidates import extract_spans, generate_candidates, parse_number
from avito_price.data import Dialog, Message


def texts(s):
    return [s[x.start:x.end] for x in extract_spans(s)]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("За 12 тысяч заберу.", ["12 тысяч"]),  # sentence-final dot is not part of the span
        ("Ну максимум 13 тысяч.", ["13 тысяч"]),
        ("Могу за 14.", ["14"]),
        ("Возьму за 55к", ["55к"]),
        ("отдам за 25000р", ["25000р"]),
        ("давай 100.000 р", ["100.000 р"]),
        ("1 000 000 устроит", ["1 000 000"]),
        ("до 3 850 000 рублей", ["3 850 000 рублей"]),
        ("за 40 тыс рублей", ["40 тыс рублей"]),
        ("за 1 млн", ["1 млн"]),
        ("1мл", ["1мл"]),
        ("450т", ["450т"]),
        ("5.800.000", ["5.800.000"]),
        ("12,5к", ["12,5к"]),
        ("за сто отдадите?", ["сто"]),
        ("двести пятьдесят тысяч рублей", ["двести пятьдесят тысяч рублей"]),
        ("полтора миллиона", ["полтора миллиона"]),
        ("за тысячу?", ["тысячу"]),
    ],
)
def test_price_spans(text, expected):
    assert texts(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Завтра в 12:30",
        "с 31.12.2025 свободно",
        "позвоните +7 999 123 45 67",
        "привет \\uD83E\\uDEF6",  # literal emoji escape carries digits (83, 06, ...)
        "<PERSON_NAME-#0> здравствуйте <URL-#1>",
        "спасибо тысяч",  # lone plural multiplier is not a price
    ],
)
def test_non_price_text_yields_nothing(text):
    assert texts(text) == []


@pytest.mark.parametrize("text,expected", [
    ("12000 т", ["12000 т", "12000"]), ("5т.р", ["5т.р"]), ("700 т р", ["700 т р"]), ("6 млн.руб", ["6 млн.руб"]),
    ("25 тысч", ["25 тысч"]), ("3700 000₽", ["3700 000₽"]), ("70. 000", ["70. 000"]), ("1.500.000.Р", ["1.500.000.Р"]),
    ("за сорок восемь отдашь", ["сорок восемь"]), ("Полтора собираем", ["Полтора"]), ("можно и лям", ["лям"]),
    ("за сотку заберу", ["сотку"]), ("400_450", ["400", "450"]),
])
def test_real_data_formats(text, expected):
    assert texts(text) == expected


def test_dotted_abbreviation_emits_both_variants():
    assert texts("отдам за 600т.р.") == ["600т.р", "600т.р."]
    assert texts("за 5 тыс.") == ["5 тыс", "5 тыс."]  # both variants offered; the model picks


def test_spaced_single_letter_unit_is_not_a_preposition():
    assert texts("5 к вечеру") == ["5", "5 к"] or sorted(texts("5 к вечеру")) == ["5", "5 к"]
    assert "10 к" in texts("10 к") and "10" in texts("10 к")


def test_unit_guard():
    assert texts("5 кг") == ["5"]
    assert texts("10 км") == ["10"]
    assert texts("2 комнаты") == ["2"]


def test_values():
    spans = {s.core or "w": s for s in extract_spans("55к и 1 млн и 12,5к")}
    assert spans["55"].value == 55_000
    assert spans["1"].value == 1_000_000
    assert spans["12,5"].value == 12_500
    assert parse_number("1.350") == 1350 and parse_number("1.8") == 1.8 and parse_number("1 000,50") == 1000.5


def test_buyer_only():
    d = Dialog("007", "Goods", [Message(False, "За 12 тысяч заберу."), Message(True, "Могу за 14."), Message(False, "Ну максимум 13 тысяч.")])
    cs = generate_candidates(d)
    assert [c.text for c in cs] == ["12 тысяч", "13 тысяч"]
    assert [c.msg_idx for c in cs] == [0, 2]
    assert len({c.key for c in cs}) == 2
