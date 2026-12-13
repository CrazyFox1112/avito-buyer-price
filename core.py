"""Data loading, the competition metric and a literal-price candidate extractor."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def load_data(path):
    """Keep every field as text, including leading-zero identifiers and NONE."""
    path = Path(path)
    result = {}
    if path.is_file():
        with zipfile.ZipFile(path) as archive:
            for split in ("train", "val", "test"):
                names = [n for n in archive.namelist() if Path(n).name == f"{split}.csv"]
                if len(names) != 1:
                    raise ValueError(f"Expected one {split}.csv, got {names}")
                with io.TextIOWrapper(archive.open(names[0]), encoding="utf-8-sig", newline="") as f:
                    result[split] = list(csv.DictReader(f))
    else:
        for split in ("train", "val", "test"):
            with (path / f"{split}.csv").open(encoding="utf-8-sig", newline="") as f:
                result[split] = list(csv.DictReader(f))
    for split, rows in result.items():
        for row in rows:
            row["messages"] = json.loads(row["payload"])
            if row["vertical"] not in VERTICALS:
                raise ValueError(f"Unexpected vertical in {split}")
            if any(type(m["side"]) is not bool or not isinstance(m["text"], str)
                   for m in row["messages"]):
                raise ValueError("Invalid message schema")
            if "target" in row and not row["target"]:
                raise ValueError("Empty gold target")
    ids = [r["chat_id"] for r in result["test"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate test identifiers")
    return result


def evaluate(rows, predictions):
    """Exact-price F1 by vertical; correct NONE contributes to no counter."""
    if len(rows) != len(predictions):
        raise ValueError("Prediction length mismatch")
    if any(not isinstance(p, str) or not p for p in predictions):
        raise ValueError("Each prediction must be nonempty text")
    scores = {}
    for vertical in VERTICALS:
        pairs = [(r["target"], p) for r, p in zip(rows, predictions) if r["vertical"] == vertical]
        t = sum(g != NONE for g, _ in pairs)
        p = sum(a != NONE for _, a in pairs)
        c = sum(g == a and g != NONE for g, a in pairs)
        scores[vertical] = {"f1": 2*c/(p+t) if p+t else 0.0,
                            "precision": c/p if p else 0.0, "recall": c/t if t else 0.0,
                            "correct": c, "predicted": p, "gold": t, "rows": len(pairs)}
    return {"macro_f1": sum(s["f1"] for s in scores.values())/4, "verticals": scores}


def write_predictions(rows, predictions, path):
    if len(rows) != len(predictions) or any(not isinstance(p, str) or not p for p in predictions):
        raise ValueError("Invalid predictions")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((r["chat_id"], p) for r, p in zip(rows, predictions))
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["chat_id", "target_price"]:
            raise AssertionError("Invalid CSV header")
        written = list(reader)
    assert [r["chat_id"] for r in written] == [r["chat_id"] for r in rows]
    assert [r["target_price"] for r in written] == list(predictions)
    assert len({r["chat_id"] for r in written}) == len(written)


def dump_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def payload_key(row):
    # JSON serialization differences must not allow the same chat into both splits.
    return hashlib.sha256(json.dumps(row["messages"], ensure_ascii=False,
                                    sort_keys=True).encode()).hexdigest()


def clean_training(train, val):
    groups = defaultdict(list)
    for row in train:
        groups[payload_key(row)].append(row)
    val_keys = {payload_key(r) for r in val}
    cleaned, report = [], Counter()
    for key, group in groups.items():
        if key in val_keys:
            report["rows_overlapping_provided_val"] += len(group)
        elif len({r["target"] for r in group}) > 1:
            report["rows_with_conflicting_duplicate_labels"] += len(group)
        else:
            cleaned.append(group[0])
            report["exact_duplicate_rows_removed"] += len(group)-1
    report["input_rows"] = len(train)
    report["clean_rows"] = len(cleaned)
    return cleaned, dict(report)


def group_ids(rows):
    """Keep rows joined by the same identifier or identical messages together."""
    parents = list(range(len(rows)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        for key in (("id", row["chat_id"]), ("payload", payload_key(row))):
            if key in seen:
                parents[find(i)] = find(seen[key])
            seen[key] = i
    return [find(i) for i in range(len(rows))]


def grouped_folds(rows, seed=42):
    from sklearn.model_selection import StratifiedGroupKFold
    groups = group_ids(rows)
    labels = [r["vertical"] + ":" + str(r["target"] != NONE) for r in rows]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return splitter.split(rows, labels, groups)


def split_training(rows, seed=42):
    fit, dev = next(grouped_folds(rows, seed))
    return [rows[i] for i in fit], [rows[i] for i in dev]


NUMBER = re.compile(r"(?<!\d)(?:\d{1,4}(?:[ \u00a0\u202f.,]\d{3})+|\d+)(?:[.,]\d+)?")
UNIT = re.compile(
    r"[ \t\u00a0]*(?:т\.?[ \t]*р\.?|тысяч(?:[аиуы])?|тысч|тыс\.?|миллион(?:а|ов)?|"
    r"млн\.?|мил\.?|лям(?:а|ов)?|руб(?:лей|ля|ль)?\.?|рэ|[мрткk]\.?|₽|€|\$|евро|доллар(?:а|ов)?)",
    re.IGNORECASE)
WORD = re.compile(
    r"\b(?:ноль|нул[ья]|один|одну|одна|два|две|двух|три|тр[её]х|четыре|пять|шесть|семь|"
    r"восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|"
    r"шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|"
    r"шестьдесят|семьдесят|восемьдесят|девяносто|сто|ста|двести|двухсот|триста|тр[её]хсот|"
    r"четыреста|четыр[её]хсот|пятьсот|пятисот|шестьсот|семьсот|восемьсот|девятьсот|"
    r"тысяч[аеиуы]?|миллион(?:а|ов)?|лям(?:а|ов)?|полтор[аы]|косар[ьяю]|косарь|"
    r"сотк[ауи]|сотен|сотни|рублей|рубля|рубль)\b", re.IGNORECASE)
PLACEHOLDER = re.compile(r"<[^>]*>")


def extract_candidates(row):
    """High-recall literal spans. The learned model disambiguates their meanings."""
    result = []
    for mi, message in enumerate(row["messages"]):
        if message["side"] is not False:
            continue
        text = message["text"]
        hidden = [(m.start(), m.end()) for m in PLACEHOLDER.finditer(text)]
        spans = set()
        for match in NUMBER.finditer(text):
            if any(a <= match.start() < b for a, b in hidden):
                continue
            start, end = match.span()
            spans.add((start, end))
            for _ in range(2):
                unit = UNIT.match(text, end)
                if unit is None:
                    break
                end = unit.end()
                # Do not consume the first letter of an ordinary following word.
                if end < len(text) and text[end].isalpha():
                    break
                spans.add((start, end))
                if text[end-1:end] == ".":
                    spans.add((start, end-1))
        words = list(WORD.finditer(text))
        for wi, word in enumerate(words):
            end = word.end()
            spans.add((word.start(), end))
            for other in words[wi+1:wi+8]:
                if not re.fullmatch(r"[ \t\u00a0]+", text[end:other.start()]):
                    break
                end = other.end()
                spans.add((word.start(), end))
        for start, end in sorted(spans):
            fragment = text[start:end]
            if len(fragment) <= 100:
                result.append({"message": mi, "start": start, "end": end, "text": fragment})
    return result


def best_threshold(rows, texts, scores):
    """Maximize exact F1, processing equal-score candidates as a single group."""
    if not (len(rows) == len(texts) == len(scores)):
        raise ValueError("Calibration length mismatch")
    gold_count = sum(r["target"] != NONE for r in rows)
    order = sorted((i for i, text in enumerate(texts) if text != NONE),
                   key=lambda i: scores[i], reverse=True)
    best_f1, threshold, correct, predicted, pos = 0., 1e30, 0, 0, 0
    while pos < len(order):
        score = float(scores[order[pos]])
        while pos < len(order) and float(scores[order[pos]]) == score:
            i = order[pos]
            predicted += 1
            correct += texts[i] == rows[i]["target"]
            pos += 1
        f1 = 2*correct/(predicted+gold_count) if predicted+gold_count else 0.
        if f1 > best_f1:
            best_f1, threshold = f1, score
    return threshold


def calibrate(rows, texts, scores, min_positives=80):
    global_threshold = best_threshold(rows, texts, scores)
    thresholds = {"global": global_threshold}
    # Only use a category-specific threshold when internal dev has enough positives.
    for vertical in VERTICALS:
        ids = [i for i, r in enumerate(rows) if r["vertical"] == vertical]
        if sum(rows[i]["target"] != NONE for i in ids) >= min_positives:
            thresholds[vertical] = best_threshold([rows[i] for i in ids],
                                                 [texts[i] for i in ids], [scores[i] for i in ids])
    return thresholds


def apply_threshold(rows, texts, scores, thresholds):
    return [text if text != NONE and score >= thresholds.get(r["vertical"], thresholds["global"])
            else NONE for r, text, score in zip(rows, texts, scores)]
