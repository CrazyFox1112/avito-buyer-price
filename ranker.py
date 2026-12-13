"""A model for choosing the best-priced span, calibrated on out-of-fold predictions."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from threadpoolctl import threadpool_limits

from core import NONE, apply_threshold, calibrate, grouped_folds
from features import candidate_features, discover_models


class CandidateReranker:
    def __init__(self, model_names=None, threads=4, seed=42):
        self.model_names = model_names
        self.threads = threads
        self.struct = DictVectorizer(sparse=False, dtype=np.float32)
        self.classifier = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=.05, max_depth=4, max_leaf_nodes=15,
            min_samples_leaf=30, l2_regularization=5., early_stopping=False, random_state=seed)

    def _matrix(self, examples, fit=False):
        return self.struct.fit_transform(examples) if fit else self.struct.transform(examples)

    def fit(self, rows, candidate_lists):
        if len(rows) != len(candidate_lists):
            raise ValueError("Row/candidate length mismatch")
        if self.model_names is None:
            self.model_names = discover_models(candidate_lists)
        examples, labels, skipped, used = [], [], 0, 0
        for row, candidates in zip(rows, candidate_lists):
            if row["target"] != NONE and not any(c["text"] == row["target"] for c in candidates):
                skipped += 1
                continue
            if candidates:
                used += 1
            examples.extend(candidate_features(row, candidates, self.model_names))
            labels.extend(int(c["text"] == row["target"]) for c in candidates)
        if not examples or len(set(labels)) < 2:
            raise ValueError("Reranker training requires candidate examples from both classes")
        with threadpool_limits(limits=self.threads):
            self.classifier.fit(self._matrix(examples, fit=True), np.asarray(labels, dtype=np.int32))
        self.fit_report = {"rows": len(rows), "used_chats": used, "examples": len(labels),
                           "positive_candidates": sum(labels), "positive_chats_skipped": skipped}
        return self

    def predict_raw(self, rows, candidate_lists):
        if len(rows) != len(candidate_lists):
            raise ValueError("Row/candidate length mismatch")
        texts, scores = [], []
        for offset in range(0, len(rows), 128):
            chunk, candidates_chunk = rows[offset:offset+128], candidate_lists[offset:offset+128]
            examples = [feature for row, candidates in zip(chunk, candidates_chunk)
                        for feature in candidate_features(row, candidates, self.model_names)]
            with threadpool_limits(limits=self.threads):
                probabilities = self.classifier.predict_proba(self._matrix(examples))[:, 1] if examples else []
            position = 0
            for candidates in candidates_chunk:
                if not candidates:
                    texts.append(NONE)
                    scores.append(-1e30)
                    continue
                local = probabilities[position:position+len(candidates)]
                best = int(np.argmax(local))
                texts.append(candidates[best]["text"])
                scores.append(float(local[best]))
                position += len(candidates)
        return texts, scores

    def predict(self, rows, candidate_lists):
        texts, scores = self.predict_raw(rows, candidate_lists)
        return apply_threshold(rows, texts, scores, self.thresholds)


def fit_calibrated(rows, candidates, seed=42):
    """Estimate rejection thresholds on held-out chats, then fit on all dev chats."""
    names = discover_models(candidates)
    texts, scores = [None] * len(rows), [None] * len(rows)
    for fold, (train_ids, valid_ids) in enumerate(grouped_folds(rows, seed), 1):
        print(f"Reranker fold {fold}/5", flush=True)
        model = CandidateReranker(names, seed=seed).fit(
            [rows[i] for i in train_ids], [candidates[i] for i in train_ids])
        predictions, margins = model.predict_raw(
            [rows[i] for i in valid_ids], [candidates[i] for i in valid_ids])
        for i, text, score in zip(valid_ids, predictions, margins):
            texts[i], scores[i] = text, score
    thresholds = calibrate(rows, texts, scores)
    final = CandidateReranker(names, seed=seed).fit(rows, candidates)
    final.thresholds = thresholds
    return final
