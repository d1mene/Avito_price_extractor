"""Dialog loading and answer-file I/O."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


@dataclass(frozen=True)
class Message:
    side: bool  # False = buyer, True = seller (as in the task statement)
    text: str


@dataclass
class Dialog:
    chat_id: str  # always a string: ids may carry leading zeros
    vertical: str
    messages: list[Message] = field(default_factory=list)
    target: str | None = None  # None on test; "NONE" when there is no buyer price

    @property
    def has_price(self) -> bool:
        return self.target not in (None, NONE)


def parse_payload(payload: str) -> list[Message]:
    return [Message(bool(m.get("side")), str(m.get("text") or "")) for m in json.loads(payload)]


def load_dialogs(path: str | Path) -> list[Dialog]:
    # keep_default_na=False: the literal "NONE" (and ids like "007") must survive untouched.
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = {"chat_id", "vertical", "payload"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    targets = df["target"].tolist() if "target" in df.columns else [None] * len(df)
    dialogs = [
        Dialog(cid, vert, parse_payload(payload), tgt)
        for cid, vert, payload, tgt in zip(df["chat_id"], df["vertical"], df["payload"], targets)
    ]
    return _dedupe(dialogs, path) if "target" in df.columns else dialogs


def _dedupe(dialogs: list[Dialog], path) -> list[Dialog]:
    """train.csv contains a few chat_ids twice (identical payload, sometimes conflicting labels).
    Keep one per id, preferring the priced label: ids must be unique for candidate keys and OOF folds."""
    best: dict[str, Dialog] = {}
    for d in dialogs:
        old = best.get(d.chat_id)
        if old is None or (not old.has_price and d.has_price):
            best[d.chat_id] = d
    if len(best) != len(dialogs):
        print(f"[data] {path}: dropped {len(dialogs) - len(best)} duplicate chat_id rows")
    return list(best.values())


def write_answer(preds: dict[str, str], dialogs: list[Dialog], path: str | Path) -> None:
    """One row per test chat_id; missing predictions default to NONE. csv quotes '12,5к' for us."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["chat_id", "target_price"])
        for d in dialogs:
            val = preds.get(d.chat_id, NONE)
            w.writerow([d.chat_id, val if val and val.strip() else NONE])


def validate_answer(path: str | Path, dialogs: list[Dialog]) -> list[str]:
    """Re-read the file the way the grader will and return a list of problems (empty = OK)."""
    problems: list[str] = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != ["chat_id", "target_price"]:
        problems.append(f"bad header: {rows[0] if rows else None}")
    body = rows[1:]
    ids = [r[0] for r in body if r]
    if any(len(r) != 2 for r in body):
        problems.append("rows with != 2 fields")
    if len(ids) != len(set(ids)):
        problems.append("duplicate chat_id")
    if set(ids) != {d.chat_id for d in dialogs}:
        problems.append("chat_id set differs from test.csv")
    if any(len(r) == 2 and r[1] == "" for r in body):
        problems.append("empty target_price (counts as a format error)")
    return problems
