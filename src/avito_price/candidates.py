"""High-recall price-candidate generation.

Design: the gold answer is always a verbatim substring of a buyer message (67/67 on the sample), and
annotators always keep the adjacent unit/currency ("40 тыс рублей", "25000р", "100.000 р") but drop
sentence-final punctuation. So a candidate is the *maximal* number+unit span, one per number.
Deciding whether a span is a price, and whose price it is, is left to the models.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .data import Dialog

# --------------------------------------------------------------------------------------------
# 1. Masking: regions that contain digits but are never prices. Offsets are preserved (\x00 fill).
# --------------------------------------------------------------------------------------------
_MASKS = [
    re.compile(r"<[A-Za-z_]+(?:-#?\d+)?>"),  # <PERSON_NAME-#0>, <URL-#1>, <IMAGE>
    re.compile(r"\\+u[0-9A-Fa-f]{4}"),  # literal emoji escapes: \uD83E\uDEF6
    re.compile(r"https?://\S+|www\.\S+"),
    re.compile(r"(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?!\d)"),  # 12:30
    re.compile(r"(?<!\d)\d{1,2}[./]\d{1,2}[./]\d{2,4}(?!\d)"),  # 31.12.2025
    re.compile(r"(?<![\d.,])(?:\+7|\+?8|7)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?!\d)"),  # phones
]


def mask(text: str) -> str:
    chars = list(text)
    for rx in _MASKS:
        for m in rx.finditer(text):
            for i in range(m.start(), m.end()):
                chars[i] = "\x00"
    return "".join(chars)


# --------------------------------------------------------------------------------------------
# 2. Digit candidates
# --------------------------------------------------------------------------------------------
_SEP = r"(?:[ \u00a0\u202f.,]|\.\s)"
_NUM = (rf"(?:(?:\d{{1,3}}|\d{{4,9}})(?:{_SEP}\d{{3}})+(?:[.,]\d{{1,2}})?(?!\d)|\d+(?:[.,]\d+)?)")  # 1 000 000 | 3700 000 | 70. 000
_W_LONG = (
    r"(?:тысяч[а-яё]*|тысч[а-яё]*|тыщ[а-яё]*|тыс|миллион[а-яё]*|мильон[а-яё]*|милион[а-яё]*|млн|млрд|мил|мл|лям[а-яё]*"
    r"|рублей|рубля|рубль|руб|рэ|usd|eur|долл[а-яё]*|евро|бакс[а-яё]*|дирхам[а-яё]*|т\.?\s?р|тр|р)"
)
_W_REST = _W_LONG  # tokens allowed *after* the first unit token (never bare к/т/м)
_SYM = r"[₽$€]"
_G = r"(?![а-яёa-z\d])"  # "5 кг" / "5 км" / "2 комнаты" must not read к/км/комн as a unit
_UNIT = (
    rf"(?:(?:кк|kk|к|k|т|м){_G}"  # attached: 55к, 450т, 1м
    rf"|(?:\.|\s)?{_W_LONG}{_G}"
    rf"|\s(?:к|k|т){_G}"  # spaced "12000 т" / "10 к"; "5 к вечеру" is handled by also emitting the bare number
    rf"|\s?{_SYM})"
    rf"(?:(?:\.\s?|\s)?(?:{_W_REST}{_G}|{_SYM}))*"  # т.р / т р / млн.руб / тыс рублей
)
_DIGIT_RX = re.compile(
    rf"(?:(?<![^\W_])|(?<=\bза)|(?<=\bдо)|(?<=\bот)|(?<=\bпо))(?P<num>{_NUM})(?P<unit>{_UNIT})?(?!\d)",
    re.IGNORECASE,
)
_UNIT_TOKEN = re.compile(
    r"кк|kk|тысяч[а-яё]*|тысч[а-яё]*|тыщ[а-яё]*|тыс|т\.?\s?р|тр|миллион[а-яё]*|мильон[а-яё]*|милион[а-яё]*|млн|млрд|мил|мл"
    r"|лям[а-яё]*|рублей|рубля|рубль|руб|рэ|usd|eur|долл[а-яё]*|евро|бакс[а-яё]*|дирхам[а-яё]*|[₽$€]|к|k|т|м|р",
    re.IGNORECASE,
)


def _unit_info(unit: str) -> tuple[str, float]:
    """-> (kind of first unit token, multiplier). kinds: '', k, thousand, million, rub, usd, eur."""
    kind, mult = "", 1.0
    for i, tok in enumerate(_UNIT_TOKEN.findall(unit.lower())):
        if tok in ("кк", "kk", "м") or tok.startswith(("миллион", "мильон", "милион", "млн", "мил", "мл", "лям")):
            k, m = "million", 1e6
        elif tok == "млрд":
            k, m = "million", 1e9
        elif tok in ("к", "k", "т"):
            k, m = "k", 1e3
        elif tok.startswith(("тыс", "тыщ")) or re.fullmatch(r"т\.?\s?р|тр", tok):
            k, m = "thousand", 1e3
        elif tok in ("$", "usd") or tok.startswith(("долл", "бакс")):
            k, m = "usd", 1.0
        elif tok in ("€", "eur", "евро"):
            k, m = "eur", 1.0
        else:
            k, m = "rub", 1.0
        if i == 0:
            kind = k
        mult = max(mult, m)
    return kind, mult


def parse_number(raw: str) -> float:
    s = re.sub(r"[\u00a0\u202f]", " ", raw).strip()
    s = re.sub(r"\.\s(?=\d{3}\b)", ".", s)
    m = re.fullmatch(r"(\d+(?:[ .,]\d{3})+)(?:[.,](\d{1,2}))?", s)
    if m:  # grouped thousands (optionally + decimals): 1 000 000 / 5.800.000 / 1.350 / 3700 000
        whole = re.sub(r"[ .,]", "", m.group(1))
        return float(whole + ("." + m.group(2) if m.group(2) else ""))
    return float(s.replace(" ", "").replace(",", "."))


# --------------------------------------------------------------------------------------------
# 3. Number words: "сто", "двести пятьдесят тысяч", "полтора миллиона рублей"
# --------------------------------------------------------------------------------------------
_NUMW: dict[str, float] = {}
for _i, _w in enumerate(
    "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать "
    "четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split()
):
    _NUMW[_w] = float(_i)
_NUMW.update({"одна": 1, "одну": 1, "две": 2, "полтора": 1.5, "полторы": 1.5, "сотку": 100, "сотка": 100,
              "десятку": 10, "полтинник": 50, "полтос": 50, "пятихатку": 500, "косарь": 1e3, "косаря": 1e3})
_NUMW.update({w: 10.0 * (i + 2) for i, w in enumerate(
    "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split())})
_NUMW.update({w: 100.0 * (i + 1) for i, w in enumerate(
    "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split())})
_MULTW = {"лям": 1e6, "ляма": 1e6, "лямов": 1e6, "мильон": 1e6, "милион": 1e6, "мильона": 1e6, "милиона": 1e6, "тыща": 1e3, "тыщу": 1e3, "тыщи": 1e3,
          "тысяча": 1e3, "тысячу": 1e3, "тысячи": 1e3, "тысяч": 1e3, "тыс": 1e3,
          "миллион": 1e6, "миллиона": 1e6, "миллионов": 1e6, "млн": 1e6}
_STANDALONE_MULT = {"тысяча", "тысячу", "миллион", "лям", "ляма", "лямов", "мильон", "милион", "тыща", "тыщу"}  # "за тысячу" is a price; a lone "тысяч" is not
_CURW = {"рублей", "рубля", "рубль", "руб", "р", "рэ"}
_WORD_TOK = re.compile(r"[а-яё]+", re.IGNORECASE)


def _scan_words(masked: str, occupied: list[tuple[int, int]]) -> list["Span"]:
    toks = [(m.group().lower(), m.start(), m.end()) for m in _WORD_TOK.finditer(masked)]
    toks = [t for t in toks if not any(a < t[2] and t[1] < b for a, b in occupied)]
    out: list[Span] = []
    i = 0
    while i < len(toks):
        w0 = toks[i][0]
        if w0 not in _NUMW and w0 not in _MULTW:
            i += 1
            continue
        total = cur = 0.0
        n_num = 0
        mult_seen = False
        k = i
        while k < len(toks):
            w, s, e = toks[k]
            if k > i and masked[toks[k - 1][2]:s].strip():  # something non-space between words
                break
            if w in _NUMW:
                cur += _NUMW[w]
                n_num += 1
            elif w in _MULTW:
                total += (cur or 1.0) * _MULTW[w]
                cur, mult_seen = 0.0, True
            else:
                break
            k += 1
        if k == i:
            i += 1
            continue
        end = toks[k - 1][2]
        cur_kind = ""
        if k < len(toks) and toks[k][0] in _CURW and not masked[end:toks[k][1]].strip():
            end, cur_kind = toks[k][2], "rub"
            k += 1
        value = total + cur
        only_mult = n_num == 0 and toks[i][0] not in _STANDALONE_MULT
        if not only_mult and value > 0:  # low-value words ("три", "сорок восемь") are real prices; the model decides
            kind = "million" if value >= 1e6 else ("thousand" if mult_seen else cur_kind)
            out.append(Span(toks[i][1], end, value, "word", kind, ""))
        i = max(k, i + 1)
    return out


# --------------------------------------------------------------------------------------------
# 4. Public API
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Span:
    start: int
    end: int
    value: float
    kind: str  # "digit" | "word"
    unit: str  # "", k, thousand, million, rub, usd, eur
    core: str  # raw digit string ("" for words)


def extract_spans(text: str) -> list[Span]:
    masked = mask(text)
    spans: list[Span] = []
    for m in _DIGIT_RX.finditer(masked):
        core, unit = m.group("num"), m.group("unit") or ""
        if len(re.sub(r"\D", "", core)) > 10:
            continue
        ukind, mult = _unit_info(unit) if unit else ("", 1.0)
        try:
            val = parse_number(core) * mult
        except ValueError:
            continue
        spans.append(Span(m.start(), m.end(), val, "digit", ukind, core))
        ul = unit.lower().strip()
        # Annotators keep the final dot of an abbreviation ("3.5млн.", "т.р.") only some of the time,
        # so for abbreviation units followed by '.' emit both variants and let the model choose.
        if unit and masked[m.end():m.end() + 1] == "." and ("." in unit or re.search(r"(?:^|[^а-яёa-z])(тыс|млн|мл|мил|млрд|т|к|k|р|руб|тр|рэ|м)$", ul)):
            spans.append(Span(m.start(), m.end() + 1, val, "digit", ukind, core))
        # a spaced single-letter unit is often a preposition ("5 к вечеру"): also offer the bare number
        if re.fullmatch(r"\s(?:к|k|т)", unit.lower()):
            spans.append(Span(m.start(), m.start() + len(core), parse_number(core), "digit", "", core))
    spans += _scan_words(masked, [(s.start, s.end) for s in spans])
    return sorted(spans, key=lambda s: s.start)


@dataclass(frozen=True)
class Candidate:
    chat_id: str
    msg_idx: int
    start: int
    end: int
    text: str
    value: float
    kind: str
    unit: str
    core: str

    @property
    def key(self) -> str:
        return f"{self.chat_id}|{self.msg_idx}|{self.start}|{self.end}"


def generate_candidates(d: Dialog) -> list[Candidate]:
    """Candidates come from buyer messages only: the task asks for the buyer's own number."""
    out = []
    for i, m in enumerate(d.messages):
        if m.side:
            continue
        for s in extract_spans(m.text):
            out.append(Candidate(d.chat_id, i, s.start, s.end, m.text[s.start:s.end], s.value, s.kind, s.unit, s.core))
    return out


def seller_numbers(d: Dialog) -> list[tuple[int, float]]:
    """(msg_idx, value) of every number in seller messages: context for 'is the buyer quoting the seller?'."""
    return [(i, s.value) for i, m in enumerate(d.messages) if m.side for s in extract_spans(m.text)]


def recall_report(dialogs: list[Dialog]) -> dict:
    """Upper bound for every downstream model: how often the gold string is among the candidates."""
    hit = tot = 0
    per: dict[str, list[int]] = {}
    misses = []
    for d in dialogs:
        if not d.has_price:
            continue
        ok = any(c.text == d.target for c in generate_candidates(d))
        tot += 1
        hit += ok
        per.setdefault(d.vertical, [0, 0])
        per[d.vertical][0] += ok
        per[d.vertical][1] += 1
        if not ok:
            misses.append((d.chat_id, d.vertical, d.target))
    return {
        "recall": hit / tot if tot else float("nan"),
        "n_priced": tot,
        "per_vertical": {v: a / b for v, (a, b) in per.items()},
        "n_candidates_per_dialog": sum(len(generate_candidates(d)) for d in dialogs) / max(len(dialogs), 1),
        "misses": misses,
    }
