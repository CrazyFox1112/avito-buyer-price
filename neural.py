"""Train answer extraction models with a no-answer score and buyer-only spans."""
from __future__ import annotations

import gc
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoConfig, AutoTokenizer, AutoModelForQuestionAnswering, get_linear_schedule_with_warmup

from core import NONE, WORD, calibrate, apply_threshold, evaluate, dump_json

QUESTION = "Какую максимальную цену покупатель предложил или назвал своим бюджетом?"


def load_qa_model(model_name, local_files_only=False):
    config = AutoConfig.from_pretrained(model_name, local_files_only=local_files_only)
    kwargs = {}
    if config.model_type == "modernbert":
        # T4 does not support FlashAttention 2. Use PyTorch SDPA explicitly and
        # avoid reference compilation so short reproducibility runs are usable.
        config.reference_compile = False
        kwargs["attn_implementation"] = "sdpa"
    return AutoModelForQuestionAnswering.from_pretrained(
        model_name, config=config, local_files_only=local_files_only, **kwargs)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_context(row, modern=False):
    text = f"Категория: {row['vertical']}\n"
    buyers = []
    for mi, message in enumerate(row["messages"]):
        if modern and re.fullmatch(r"(?:\s*<(?:IMAGE|VIDEO|AUDIO|STICKER|DOCUMENT)>\s*)+", message["text"], re.I):
            continue
        role = "Продавец" if message["side"] else "Покупатель"
        text += role + ": "
        start = len(text)
        text += message["text"]
        if message["side"] is False:
            buyers.append((start, len(text), mi))
        text += "\n"
    return text, buyers


def gold_spans(context, buyers, target):
    spans = []
    for a, b, _ in buyers:
        start = a
        while True:
            start = context.find(target, start, b)
            if start < 0:
                break
            end = start+len(target)
            # A label '100' must not align to a substring of '1000'.
            left_ok = not (target[0].isdigit() and start > a and context[start-1].isdigit())
            right_ok = not (target[-1].isdigit() and end < b and context[end].isdigit())
            if left_ok and right_ok:
                spans.append((start, end))
            start += 1
    return spans


class SpanDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=512, stride=96, training=False, modern=False):
        self.rows, self.features, self.meta = rows, [], []
        self.contexts, self.buyer_ranges = [], []
        self.report = Counter()
        for ri, row in enumerate(rows):
            context, buyers = make_context(row, modern)
            self.contexts.append(context)
            self.buyer_ranges.append(buyers)
            target = row.get("target", NONE)
            gold = gold_spans(context, buyers, target) if target != NONE else []
            if training and target != NONE and not gold:
                self.report["positive_rows_without_buyer_span_skipped"] += 1
                continue
            encoded = tokenizer(QUESTION, context, truncation="only_second", max_length=max_length,
                                stride=stride, return_overflowing_tokens=True, return_offsets_mapping=True)
            row_features = []
            any_aligned = False
            for wi, input_ids in enumerate(encoded["input_ids"]):
                offsets = encoded["offset_mapping"][wi]
                seq = encoded.sequence_ids(wi)
                # Byte-level tokenizers can include a preceding space in the
                # token's character span. Answers exclude outer whitespace,
                # while all original internal spacing must remain unchanged.
                # Normalize offsets without looking at the training target.
                offsets = list(offsets)
                for ti, ((a, b), sequence) in enumerate(zip(offsets, seq)):
                    if modern and sequence == 1:
                        while a < b and context[a].isspace():
                            a += 1
                        while b > a and context[b-1].isspace():
                            b -= 1
                        offsets[ti] = (a, b)
                owners = [-1]*len(input_ids)
                for ti, ((a, b), sequence) in enumerate(zip(offsets, seq)):
                    if sequence == 1 and b > a:
                        for ma, mb, mi in buyers:
                            if ma <= a and b <= mb:
                                owners[ti] = mi
                                break
                allowed = [owner >= 0 for owner in owners]
                allowed[0] = True  # [CLS] represents NONE.
                starts = {a: i for i, (a, b) in enumerate(offsets) if owners[i] >= 0}
                ends = {b: i for i, (a, b) in enumerate(offsets) if owners[i] >= 0}
                pairs = [(starts[a], ends[b]) for a, b in gold if a in starts and b in ends]
                if pairs:
                    any_aligned = True
                feature = {key: encoded[key][wi] for key in tokenizer.model_input_names if key in encoded}
                feature["allowed"] = allowed
                feature["pairs"] = pairs or [(0, 0)]
                feature["vertical"] = row["vertical"]
                row_features.append((feature, {"row": ri, "offsets": offsets, "owners": owners}))
            if training and target != NONE and not any_aligned:
                self.report["positive_rows_with_unalignable_token_boundaries_skipped"] += 1
                continue
            for feature, meta in row_features:
                feature["window_weight"] = 1/len(row_features)
                self.features.append(feature)
                self.meta.append(meta)
        self.report["windows"] = len(self.features)
        self.report["rows"] = len(rows)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return index, self.features[index]


def collator(tokenizer, vertical_weights=None, class_weights=None):
    def collate(examples):
        ids, features = zip(*examples)
        model_input = [{k: f[k] for k in tokenizer.model_input_names if k in f} for f in features]
        padded = tokenizer.pad(model_input, return_tensors="pt", pad_to_multiple_of=8)
        mask = torch.zeros_like(padded["input_ids"], dtype=torch.bool)
        for i, feature in enumerate(features):
            mask[i, :len(feature["allowed"])] = torch.tensor(feature["allowed"])
        weights = torch.tensor([f["window_weight"]*(vertical_weights or {}).get(f["vertical"], 1.)
                                *(class_weights or {}).get((f["vertical"], f["pairs"] != [(0, 0)]), 1.)
                                for f in features], dtype=torch.float32)
        return ids, padded, mask, [f["pairs"] for f in features], weights
    return collate


def marginal_loss(start_logits, end_logits, mask, pairs, weights):
    start = start_logits.float().masked_fill(~mask, -1e4).log_softmax(-1)
    end = end_logits.float().masked_fill(~mask, -1e4).log_softmax(-1)
    losses = []
    for i, alternatives in enumerate(pairs):
        # All buyer occurrences of the same gold string are legitimate positions.
        log_probabilities = torch.stack([start[i, s]+end[i, e] for s, e in alternatives])
        losses.append(-torch.logsumexp(log_probabilities, dim=0))
    losses = torch.stack(losses)
    return (losses*weights).sum()/weights.sum().clamp_min(1e-8)


@torch.inference_mode()
def predict_raw(model, dataset, tokenizer, batch_size=32, device="cuda"):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator(tokenizer))
    texts, scores = [NONE]*len(dataset.rows), [-1e30]*len(dataset.rows)
    for ids, batch, mask, _, _ in loader:
        output = model(**{k: v.to(device) for k, v in batch.items()})
        start = output.start_logits.float().cpu().masked_fill(~mask, -1e4).numpy()
        end = output.end_logits.float().cpu().masked_fill(~mask, -1e4).numpy()
        for i, fi in enumerate(ids):
            meta = dataset.meta[fi]
            ri, offsets, owners = meta["row"], meta["offsets"], meta["owners"]
            context = dataset.contexts[ri]
            length = len(offsets)
            null = float(start[i, 0]+end[i, 0])
            start_ids = np.argsort(start[i, :length])[-20:]
            end_ids = np.argsort(end[i, :length])[-20:]
            for s in start_ids:
                if owners[s] < 0:
                    continue
                for e in end_ids:
                    if e < s or e-s >= 32 or owners[e] != owners[s]:
                        continue
                    a, b = offsets[s][0], offsets[e][1]
                    if b-a > 100:
                        continue
                    fragment = context[a:b]
                    # Restrict spans to plausible amounts, without normalizing their spelling.
                    if not re.search(r"\d", fragment) and not WORD.search(fragment):
                        continue
                    score = float(start[i, s]+end[i, e])-null
                    if score > scores[ri]:
                        texts[ri], scores[ri] = fragment, score
    return texts, scores


def train_model(rows, model_name, out_dir, dev_rows=None, epochs=5, batch_size=24,
                learning_rate=3e-5, max_length=512, seed=73, device="cuda", modern=False):
    balance_power = .5 if modern else 0.
    seed_everything(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer with original character offsets is required")
    training = SpanDataset(rows, tokenizer, max_length=max_length, training=True, modern=modern)
    dev = SpanDataset(dev_rows, tokenizer, max_length=max_length, modern=modern) if dev_rows else None
    counts = Counter(r["vertical"] for r in rows)
    vertical_weights = {v: len(rows)/(len(counts)*n) for v, n in counts.items()}
    class_weights = {}
    for vertical, count in counts.items():
        p = sum(r.get("target", NONE) != NONE for r in rows if r["vertical"] == vertical)/count
        positive, negative = max(p, 1e-4)**(-balance_power), max(1-p, 1e-4)**(-balance_power)
        normalizer = p*positive+(1-p)*negative
        class_weights[(vertical, True)] = positive/normalizer
        class_weights[(vertical, False)] = negative/normalizer
    loader = DataLoader(training, batch_size=batch_size, shuffle=True, num_workers=0,
                        collate_fn=collator(tokenizer, vertical_weights, class_weights))
    model = load_qa_model(model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
    total_steps = len(loader)*epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(total_steps*.08)), total_steps)
    amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history, best_score, best_epoch, stale = [], -1., 0, 0
    best_thresholds = {"global": 0.}
    started = time.monotonic()
    print("TRAIN_SETUP", json.dumps({"device": device, "model": model_name,
          "epochs": epochs, "batch_size": batch_size, "training": dict(training.report),
          "dev": dict(dev.report) if dev else None}, ensure_ascii=False), flush=True)
    for epoch in range(1, epochs+1):
        model.train()
        accumulated = 0.
        for step, (_, batch, mask, pairs, weights) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if amp else "cpu", dtype=torch.float16, enabled=amp):
                output = model(**{k: v.to(device) for k, v in batch.items()})
                loss = marginal_loss(output.start_logits, output.end_logits, mask.to(device),
                                     pairs, weights.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # Keep the original BERT schedule. ModernBERT advances only on optimizer steps.
            if not modern or not amp or scaler.get_scale() >= scale_before:
                scheduler.step()
            accumulated += float(loss.detach())
            if step % 100 == 0 or step == len(loader):
                print(f"epoch={epoch}/{epochs} step={step}/{len(loader)} "
                      f"loss={accumulated/step:.4f} elapsed={time.monotonic()-started:.0f}s", flush=True)
        entry = {"epoch": epoch, "loss": accumulated/len(loader),
                 "elapsed_seconds": round(time.monotonic()-started, 1)}
        if dev is not None:
            texts, scores = predict_raw(model, dev, tokenizer, batch_size, device)
            thresholds = calibrate(dev_rows, texts, scores)
            predictions = apply_threshold(dev_rows, texts, scores, thresholds)
            entry["dev"] = evaluate(dev_rows, predictions)
            entry["thresholds"] = thresholds
            value = entry["dev"]["macro_f1"]
        else:
            value, thresholds = float(epoch), {"global": 0.}
        history.append(entry)
        print("EPOCH_RESULT", json.dumps(entry, ensure_ascii=False), flush=True)
        dump_json(history, out_dir/"history.json")
        if value > best_score:
            best_score, best_epoch, stale = value, epoch, 0
            best_thresholds = thresholds
            model.save_pretrained(out_dir/"model", safe_serialization=True)
            tokenizer.save_pretrained(out_dir/"model")
            if dev is not None:
                dump_json({"texts": texts, "scores": scores}, out_dir/"best_dev_raw.json")
            dump_json({"best_epoch": best_epoch, "thresholds": best_thresholds,
                       "max_length": max_length, "base_model": model_name,
                       "base_revision": getattr(model.config, "_commit_hash", None),
                       "seed": seed, "learning_rate": learning_rate, "balance_power": balance_power,
                       "modern": modern, "filter_pure_media": modern,
                       "training_alignment": dict(training.report)}, out_dir/"config.json")
        else:
            stale += 1
        if dev is not None and stale >= 2:
            break
    del model, optimizer, scheduler, loader
    gc.collect()
    if amp:
        torch.cuda.empty_cache()
    return {"best_epoch": best_epoch, "thresholds": best_thresholds,
            "history": history, "training_alignment": dict(training.report)}
