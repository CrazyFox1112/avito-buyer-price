"""Extract a buyer's maximum acceptable price from Avito chats."""
import argparse
import json
from pathlib import Path

import joblib

from core import (
    NONE, apply_threshold, clean_training, dump_json, evaluate, load_data,
    split_training, write_predictions,
)
from ranker import fit_calibrated
from validate_submission import validate


# Repository, immutable revision, training epochs, batch size, window, learning rate, seed
MODELS = {
    "base": ("DeepPavlov/rubert-base-cased", "4036cab694767a299f2b9e6492909664d9414229",
             4, 16, 384, 3e-5, 42),
    "tiny": ("cointegrated/rubert-tiny2", "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
             5, 24, 512, 3e-5, 42),
    "modern": ("deepvk/RuModernBERT-base", "8aee6f818db9070b635a549580dc64dcfa03e39a",
               6, 4, 1024, 2e-5, 73),
}
ROUTE = {"Goods": "modern", "Transport": "ranker", "Realty": "base", "Services": "base"}


def train(clean, fit, dev, root, device):
    from huggingface_hub import snapshot_download
    from neural import train_model

    for name, (repo, revision, epochs, batch, length, lr, seed) in MODELS.items():
        weights = "pytorch_model.bin" if name == "base" else "model.safetensors"
        source = snapshot_download(repo_id=repo, revision=revision,
                                   allow_patterns=["*.json", "vocab.txt", weights])
        kwargs = dict(batch_size=batch, max_length=length, learning_rate=lr,
                      seed=seed, device=device, modern=name == "modern")
        selected = train_model(fit, source, root/name/"selection",
                               dev_rows=dev, epochs=epochs, **kwargs)
        train_model(clean, source, root/name/"refit", epochs=selected["best_epoch"], **kwargs)


def score(rows, split, root, device):
    from candidate_scores import score_candidates

    phase = "selection" if split == "dev" else "refit"
    specs = [
        dict(name=name, model_dir=str(root/name/phase/"model"),
             max_length=length, batch_size=batch)
        for name, (_, _, _, batch, length, _, _) in MODELS.items()
    ]
    candidates = score_candidates(rows, specs, device=device, n_best=20)
    records = [dict(chat_id=r["chat_id"], vertical=r["vertical"], candidates=cs)
               for r, cs in zip(rows, candidates, strict=True)]
    dump_json({"split": split, "records": records}, root/"candidates"/f"{split}_candidates.json")


def load_scores(rows, split, root):
    path = root/"candidates"/f"{split}_candidates.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["split"] != split:
        raise ValueError("Wrong candidate split")
    result = []
    for row, record in zip(rows, saved["records"], strict=True):
        if (row["chat_id"], row["vertical"]) != (record["chat_id"], record["vertical"]):
            raise ValueError(f"Candidate order mismatch in {split}")
        for c in record["candidates"]:
            msg = row["messages"][c["message"]]
            if msg["side"] or msg["text"][c["start"]:c["end"]] != c["text"]:
                raise ValueError("Candidate must be an exact fragment of a buyer message")
        result.append(record["candidates"])
    return result


def qa_predictions(rows, candidates, name, thresholds):
    texts, scores = [], []
    for choices in candidates:
        best = next((c for c in choices if c["qa"][name]["is_top1"]), None)
        texts.append(best["text"] if best else NONE)
        scores.append(best["qa"][name]["span_margin"] if best else -1e30)
    return apply_threshold(rows, texts, scores, thresholds)


def combine(rows, predictions):
    return [predictions[ROUTE[row["vertical"]]][i] for i, row in enumerate(rows)]


def predict(data, root, output):
    # Only load a model created locally by the rank stage.
    ranker = joblib.load(root/"ranker.joblib")
    report = {"route": ROUTE, "ranker_thresholds": ranker.thresholds}
    for split in ("val", "test"):
        rows = data[split]
        candidates = load_scores(rows, split, root)
        predictions = {"ranker": ranker.predict(rows, candidates)}
        for name in ("base", "modern"):
            config = root/name/"selection"/"config.json"
            thresholds = json.loads(config.read_text(encoding="utf-8"))["thresholds"]
            predictions[name] = qa_predictions(rows, candidates, name, thresholds)
        del candidates
        selected = combine(rows, predictions)
        if split == "val":
            report["validation_by_model"] = {name: evaluate(rows, pred)
                                              for name, pred in predictions.items()}
        path = root/"val_predictions.csv" if split == "val" else output
        write_predictions(rows, selected, path)
        report[split] = validate(rows, path)
        print(split, json.dumps(report[split], ensure_ascii=False), flush=True)
    dump_json(report, root/"report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Original ZIP or CSV directory")
    parser.add_argument("--work-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--stage", choices=("all", "train", "score", "rank", "predict"), default="all")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    root = args.work_dir
    root.mkdir(exist_ok=True, parents=True)
    data = load_data(args.data)
    clean, cleaning = clean_training(data["train"], data["val"])
    fit, dev = split_training(clean)
    print("Data:", cleaning, "fit:", len(fit), "dev:", len(dev), flush=True)
    device = args.device
    if args.stage in ("all", "train", "score") and device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.stage in ("all", "train"):
        train(clean, fit, dev, root, device)
    if args.stage in ("all", "score"):
        for split in ("dev", "val", "test"):
            score(dev if split == "dev" else data[split], split, root, device)
    if args.stage in ("all", "rank"):
        ranker = fit_calibrated(dev, load_scores(dev, "dev", root))
        joblib.dump(ranker, root/"ranker.joblib")
    if args.stage in ("all", "predict"):
        predict(data, root, args.output)


if __name__ == "__main__":
    main()
