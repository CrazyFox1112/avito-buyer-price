"""Shape, numeric order, nearby words and agreement between the QA models."""
import math
import re
from decimal import Decimal, InvalidOperation

from core import NUMBER, UNIT, PLACEHOLDER


def numeric_spans(text):
    spans = []
    hidden = [m.span() for m in PLACEHOLDER.finditer(text)]
    for match in NUMBER.finditer(text):
        if any(a <= match.start() < b for a, b in hidden):
            continue
        start, end = match.span()
        for _ in range(2):
            unit = UNIT.match(text, end)
            if unit is None:
                break
            proposed = unit.end()
            if proposed < len(text) and text[proposed].isalpha():
                break
            end = proposed
        fragment = text[start:end]
        # 'к' is a scale suffix; a following full stop is sentence punctuation.
        if re.search(r"[кk]\.$", fragment, re.I):
            end -= 1
            fragment = text[start:end]
        parsed = parse_price(fragment)
        if parsed:
            spans.append({"start": start, "end": end, "text": fragment, **parsed})
    return spans


def parse_price(text):
    match = NUMBER.match(text.strip())
    if not match:
        return None
    stripped = text.strip()
    raw = match.group()
    suffix = stripped[match.end():].lower().strip()
    if suffix and not re.fullmatch(r"(?:[\s.]|тысяч[аиуы]?|тысч|тыс|миллион[аов]*|млн|мил|лям[аов]*|руб(?:лей|ля|ль)?|[мрткk]|₽|€|\$|евро|доллар[аов]*)+", suffix):
        return None
    clean = re.sub(r"[\s\u00a0\u202f]", "", raw)
    if re.fullmatch(r"\d{1,4}(?:[.,]\d{3})+", clean):
        clean = clean.replace(".", "").replace(",", "")
    else:
        clean = clean.replace(",", ".")
    try:
        number = Decimal(clean)
    except InvalidOperation:
        return None
    multiplier = Decimal(1)
    if re.search(r"млн|мил|лям|^м\.?$", suffix):
        multiplier = Decimal(1_000_000)
    elif re.search(r"тыс|[ткk]", suffix):
        multiplier = Decimal(1000)
    currency = "USD" if "$" in suffix or "доллар" in suffix else "EUR" if "€" in suffix or "евро" in suffix else "RUB"
    return {"value": number*multiplier, "number": number,
            "multiplier": multiplier, "currency": currency}


def local_features(row, candidate):
    mi, start, end = candidate["message"], candidate["start"], candidate["end"]
    messages = row["messages"]
    text = messages[mi]["text"]
    before, after = text[max(0, start-150):start], text[end:end+150]
    fragment = candidate["text"]
    structural = {
        "vertical": row["vertical"],
        "message_position": mi/max(1, len(messages)-1),
        "span_position": start/max(1, len(text)), "span_length": len(fragment)/30,
        "is_last_buyer": not any(m["side"] is False for m in messages[mi+1:]),
        "buyer_message_count": math.log1p(sum(m["side"] is False for m in messages)),
        "has_unit": bool(re.search(r"[а-яa-z₽$€]", fragment, re.I)),
        "is_question": "?" in text,
        "has_offer": bool(re.search(r"забер|возьм|куп|бюджет|предлага|готов|максим|соглас|устро", text, re.I)),
        "has_discount": bool(re.search(r"скид|скин|сброс|уступ|достав|доплат|обмен", before+after, re.I)),
        "has_reject": bool(re.search(r"дорого|не готов|не могу|не устро", text, re.I)),
    }
    return structural


def discover_models(candidate_lists):
    return sorted({name for candidates in candidate_lists for c in candidates for name in c.get("qa", {})})


def _number(value, default=0.0):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (ValueError, TypeError, OverflowError):
        return default


def _qa(candidate, model):
    item = candidate.get("qa", {}).get(model, {})
    return {"present": bool(item), "aligned": bool(item.get("aligned", False)),
            "start_margin": _number(item.get("start_margin"), -40.0),
            "end_margin": _number(item.get("end_margin"), -40.0),
            "span_margin": _number(item.get("span_margin"), -40.0),
            "is_top1": bool(item.get("is_top1", False)),
            "nbest_rank": _number(item.get("nbest_rank"), 0.0)}


def candidate_features(row, candidates, model_names):
    """Return one feature dictionary per candidate, without reading gold.

    Numeric values/ranks are explanatory features only. A model always returns
    candidate['text'] exactly; parsing never rewrites an answer.
    """
    mentions = []
    for mi, message in enumerate(row["messages"]):
        if message["side"] is False:
            mentions += [dict(span, message=mi) for span in numeric_spans(message["text"])]
    parsed = [parse_price(c["text"]) for c in candidates]
    qa_rows = [{name: _qa(c, name) for name in model_names} for c in candidates]
    summaries = {}
    for name in model_names:
        # Repeated occurrences of the same output string are one possible answer.
        by_text = {}
        for candidate, qas in zip(candidates, qa_rows):
            if qas[name]["aligned"]:
                value = qas[name]["span_margin"]
                by_text[candidate["text"]] = max(by_text.get(candidate["text"], -math.inf), value)
        scores = sorted(by_text.values(), reverse=True)
        summaries[name] = (scores[0] if scores else -40.0,
                           scores[0]-scores[1] if len(scores) >= 2 else 0.0)
    result = []
    for candidate, amount, qas in zip(candidates, parsed, qa_rows):
        structural = local_features(row, candidate)
        message = row["messages"][candidate["message"]]["text"]
        before, after = message[:candidate["start"]], message[candidate["end"]:]
        fragment = candidate["text"]
        structural.update(
            chat_length_log=math.log1p(sum(len(m["text"]) for m in row["messages"])),
            message_length_log=math.log1p(len(message)),
            candidate_count_log=math.log1p(len(candidates)),
            candidate_word_count=math.log1p(len(re.findall(r"[А-Яа-яЁёA-Za-z]+", fragment))),
            candidate_digit_count=math.log1p(sum(c.isdigit() for c in fragment)),
            candidate_comma="," in fragment, candidate_dot="." in fragment,
            candidate_question="?" in fragment, candidate_outer_space=fragment != fragment.strip(),
            candidate_currency=bool(re.search(r"₽|€|\$|руб|евро|доллар", fragment, re.I)),
            candidate_scale=bool(re.search(r"тыс|мил|млн|лям|[кk]\.?$", fragment, re.I)),
            after_offer=bool(re.search(r"(?:за|максимум|бюджет|до)\s*$", before[-60:], re.I)),
            before_offer=bool(re.match(r"\s*(?:заберу|возьму|дам|отдадите|готов)", after, re.I)),
            correction_context=bool(re.search(r"ошиб|опечат|хотел.*написать|имел.*в виду", message, re.I)),
            historical_context=bool(re.search(r"покупал|купил|продал|брал|взял", message, re.I)),
            has_later_buyer=any(m["side"] is False for m in row["messages"][candidate["message"]+1:]),
            source_count=len(candidate.get("sources", [])),
            regex_source="regex" in candidate.get("sources", []),
            same_text_occurrences=sum(m["text"].count(fragment) for m in row["messages"] if m["side"] is False),
            numeric_known=amount is not None, numeric_rank=0.0,
            numeric_value_log=0.0, numeric_multiplier_log=0.0,
            same_numeric_before=0, same_numeric_after=0,
            larger_numeric_before=0, larger_numeric_after=0,
            smaller_numeric_before=0, smaller_numeric_after=0,
            same_number_before=0, same_number_after=0, implicit_scale_mix=False,
        )
        if amount is not None:
            compatible = [m for m in mentions if m["currency"] == amount["currency"]]
            distinct = sorted({m["value"] for m in compatible} | {amount["value"]})
            structural["numeric_rank"] = distinct.index(amount["value"])/max(1, len(distinct)-1)
            structural["numeric_value_log"] = math.log1p(min(float(amount["value"]), 1e30))/30
            structural["numeric_multiplier_log"] = math.log1p(float(amount["multiplier"]))/15
            structural["numeric_currency"] = amount["currency"]
            structural["implicit_scale_mix"] = (amount["multiplier"] == 1 and amount["number"] < 1000
                                                   and any(m["multiplier"] > 1 for m in compatible))
            position = (candidate["message"], candidate["start"])
            for mention in compatible:
                other = (mention["message"], mention["start"])
                if other == position:
                    continue
                direction = "before" if other < position else "after"
                comparison = ("same" if mention["value"] == amount["value"] else
                              "larger" if mention["value"] > amount["value"] else "smaller")
                structural[f"{comparison}_numeric_{direction}"] += 1
                structural[f"same_number_{direction}"] += mention["number"] == amount["number"]
        aligned_scores = []
        for name in model_names:
            qa = qas[name]
            prefix = f"qa.{name}."
            top, gap = summaries[name]
            structural.update({prefix+key: qa[key]/10 for key in ("start_margin", "end_margin", "span_margin")})
            structural.update({prefix+"present": qa["present"], prefix+"aligned": qa["aligned"],
                               prefix+"is_top1": qa["is_top1"],
                               prefix+"nbest_present": qa["nbest_rank"] > 0,
                               prefix+"nbest_rank": qa["nbest_rank"]/20,
                               prefix+"best_span_margin": top/10,
                               prefix+"relative_to_best": (qa["span_margin"]-top)/10,
                               prefix+"best_second_gap": gap/10})
            if qa["aligned"]:
                aligned_scores.append(qa["span_margin"])
        structural["qa.aligned_count"] = len(aligned_scores)
        structural["qa.top1_count"] = sum(qas[name]["is_top1"] for name in model_names)
        structural["qa.score_spread"] = ((max(aligned_scores)-min(aligned_scores))/10
                                           if len(aligned_scores) >= 2 else 0.0)
        result.append(structural)
    return result
