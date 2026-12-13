"""Score regex and QA candidates at original buyer-message offsets."""
from __future__ import annotations

import gc
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from core import WORD, extract_candidates
from neural import SpanDataset, collator, load_qa_model

MISSING_SCORE = -40.0


@dataclass
class Window:
    row: int
    offsets: list
    owners: list
    start: np.ndarray
    end: np.ndarray
    starts: dict = field(init=False, repr=False)
    ends: dict = field(init=False, repr=False)

    def __post_init__(self):
        self.starts = {a: i for i, (a, b) in enumerate(self.offsets) if self.owners[i] >= 0}
        self.ends = {b: i for i, (a, b) in enumerate(self.offsets) if self.owners[i] >= 0}


def _without_labels(rows):
    # Do this before SpanDataset, too: even unused gold alignment must not be
    # involved in a candidate dump. Only these input fields are necessary.
    return [{"chat_id": r["chat_id"], "vertical": r["vertical"],
             "messages": [{"side": m["side"], "text": m["text"]}
                          for m in r["messages"]]} for r in rows]


def _candidate_from_context(row, buyers, start, end):
    for a, b, message in buyers:
        if a <= start < end <= b:
            left, right = start-a, end-a
            text = row["messages"][message]["text"][left:right]
            return {"message": message, "start": left, "end": right, "text": text}
    return None


def _decode_window(window, row, buyers):
    """Use exactly the original extractor's valid-span search and ordering."""
    null = float(window.start[0]+window.end[0])
    start_ids = np.argsort(window.start)[-20:]
    end_ids = np.argsort(window.end)[-20:]
    for start in start_ids:
        if window.owners[start] < 0:
            continue
        for end in end_ids:
            if end < start or end-start >= 32 or window.owners[end] != window.owners[start]:
                continue
            a, b = window.offsets[start][0], window.offsets[end][1]
            if b-a > 100:
                continue
            candidate = _candidate_from_context(row, buyers, a, b)
            if candidate is None:
                continue
            if not re.search(r"\d", candidate["text"]) and not WORD.search(candidate["text"]):
                continue
            score = float(window.start[start]+window.end[end])-null
            if math.isfinite(score):
                yield candidate, score


def _key(candidate):
    return candidate["message"], candidate["start"], candidate["end"]


def _collect_model(rows, spec, device, n_best):
    model_dir = Path(spec["model_dir"])
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Missing local QA model directory: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    if not tokenizer.is_fast:
        raise ValueError("Candidate scoring requires a fast tokenizer with original offsets")
    dataset = SpanDataset(rows, tokenizer, max_length=int(spec["max_length"]),
                          modern=spec["name"] == "modern")
    loader = DataLoader(dataset, batch_size=int(spec["batch_size"]), shuffle=False,
                        collate_fn=collator(tokenizer))
    model = load_qa_model(model_dir, local_files_only=True).to(device)
    model.eval()
    windows = [[] for _ in rows]
    ranked = [dict() for _ in rows]
    seen = [0 for _ in rows]
    print(f"CANDIDATE_MODEL name={spec['name']} rows={len(rows)} windows={len(dataset)} "
          f"batch_size={spec['batch_size']} max_length={spec['max_length']}", flush=True)
    try:
        with torch.inference_mode():
            for ids, batch, mask, _, _ in loader:
                output = model(**{k: v.to(device) for k, v in batch.items()})
                starts = output.start_logits.float().cpu().masked_fill(~mask, -1e4).numpy()
                ends = output.end_logits.float().cpu().masked_fill(~mask, -1e4).numpy()
                for bi, fi in enumerate(ids):
                    meta = dataset.meta[fi]
                    ri = meta["row"]
                    length = len(meta["offsets"])
                    window = Window(ri, meta["offsets"], meta["owners"],
                                    starts[bi, :length].copy(), ends[bi, :length].copy())
                    windows[ri].append(window)
                    for candidate, score in _decode_window(window, rows[ri], dataset.buyer_ranges[ri]):
                        seen[ri] += 1
                        key = _key(candidate)
                        previous = ranked[ri].get(key)
                        if previous is None or score > previous[1]:
                            ranked[ri][key] = (candidate, score, seen[ri])
        # A span first seen with a lower score may improve in another window.
        # Ties use the first ATTAINMENT of the maximum, as in predict_raw.
        nbest = [[(candidate, score) for candidate, score, order in
                  sorted(candidates.values(), key=lambda item: (-item[1], item[2]))[:n_best]]
                 for candidates in ranked]
        return {"windows": windows, "buyers": dataset.buyer_ranges, "nbest": nbest}
    finally:
        del model, loader, dataset, tokenizer
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


def _score_candidate(candidate, buyer_start, windows):
    a, b = buyer_start+candidate["start"], buyer_start+candidate["end"]
    start_max = end_max = span_max = -math.inf
    aligned = False
    for window in windows:
        if a not in window.starts or b not in window.ends:
            continue
        s, e = window.starts[a], window.ends[b]
        if (window.owners[s] != candidate["message"] or window.owners[e] != candidate["message"]
                or e < s or e-s >= 32 or b-a > 100):
            continue
        sm = float(window.start[s])-float(window.start[0])
        em = float(window.end[e])-float(window.end[0])
        # Keep the same float32 sum then subtraction used by predict_raw.
        margin = float(window.start[s]+window.end[e])-float(window.start[0]+window.end[0])
        if not all(math.isfinite(x) for x in (sm, em, margin)):
            continue
        aligned = True
        start_max, end_max, span_max = max(start_max, sm), max(end_max, em), max(span_max, margin)
    return {"start_margin": start_max if aligned else MISSING_SCORE,
            "end_margin": end_max if aligned else MISSING_SCORE,
            "span_margin": span_max if aligned else MISSING_SCORE,
            "aligned": aligned}


def score_candidates(rows, specs, device="cuda", n_best=20):
    """Return per-row candidate lists with QA margins for every supplied model.

    specs: list of dict(name, model_dir, max_length, batch_size).
    QA fields: start_margin, end_margin (each maximized over aligned windows),
    span_margin (max of the summed margin in ONE window), aligned, is_top1,
    nbest_rank (1-based, zero if absent). The top1 flag refers to the original
    raw QA winner before applying a NONE threshold.
    """
    if not 1 <= n_best <= 20:
        raise ValueError("n_best must be between 1 and 20")
    names = [s["name"] for s in specs]
    if not specs or len(set(names)) != len(names):
        raise ValueError("Supply at least one model and unique model names")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    rows = _without_labels(rows)
    union = [dict() for _ in rows]
    for ri, row in enumerate(rows):
        for candidate in extract_candidates(row):
            union[ri][_key(candidate)] = dict(candidate, sources=["regex"])
    model_outputs = []
    for spec in specs:
        output = _collect_model(rows, spec, device, n_best)
        model_outputs.append((spec["name"], output))
        for ri, nbest in enumerate(output["nbest"]):
            for candidate, _ in nbest:
                key = _key(candidate)
                if key not in union[ri]:
                    union[ri][key] = dict(candidate, sources=[])
                union[ri][key]["sources"].append(spec["name"])
    result = [list(candidates.values()) for candidates in union]
    for name, output in model_outputs:
        for ri, candidates in enumerate(result):
            buyer_starts = {mi: a for a, b, mi in output["buyers"][ri]}
            ranks = {_key(c): rank for rank, (c, _) in enumerate(output["nbest"][ri], 1)}
            for candidate in candidates:
                qa = _score_candidate(candidate, buyer_starts.get(candidate["message"], -10**12),
                                      output["windows"][ri])
                rank = ranks.get(_key(candidate), 0)
                qa.update(is_top1=rank == 1, nbest_rank=rank)
                candidate.setdefault("qa", {})[name] = qa
                message = rows[ri]["messages"][candidate["message"]]
                assert message["side"] is False
                assert message["text"][candidate["start"]:candidate["end"]] == candidate["text"]
    return result
