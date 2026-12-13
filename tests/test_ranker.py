import math
import unittest
from ranker import CandidateReranker
from features import candidate_features, discover_models
from core import NONE, evaluate


def qa(margin=12.0):
    return {"start_margin": margin/2, "end_margin": margin/2,
            "span_margin": margin, "aligned": True, "is_top1": True,
            "nbest_rank": 1}


def candidate(row, message, text, models=None):
    start = row["messages"][message]["text"].index(text)
    return {"message": message, "start": start, "end": start+len(text), "text": text,
            "sources": ["regex"], "qa": models or {}}


class GoldAccessForbidden(dict):
    def __getitem__(self, key):
        if key == "target":
            raise AssertionError("Gold target must never enter candidate features")
        return super().__getitem__(key)

    def get(self, key, *args):
        if key == "target":
            raise AssertionError("Gold target must never enter candidate features")
        return super().get(key, *args)


class CandidateRerankerTests(unittest.TestCase):
    def test_features_do_not_read_gold_and_preserve_dynamic_qa_models(self):
        row = {"chat_id": "007", "vertical": "Goods", "messages": [
            {"side": False, "text": "За 12,5К заберу. Максимум 13 тысяч."}]}
        candidates = [candidate(row, 0, "12,5К", {"base": qa(12)}),
                      candidate(row, 0, "13 тысяч", {"tiny": qa(8), "v2": qa(14)})]
        self.assertEqual(discover_models([candidates]), ["base", "tiny", "v2"])
        names = ["base", "tiny", "v2"]
        one = candidate_features(GoldAccessForbidden(row, target="12,5К"), candidates, names)
        two = candidate_features(GoldAccessForbidden(row, target=NONE), candidates, names)
        self.assertEqual(one, two)
        first = one[0]
        self.assertAlmostEqual(first["qa.base.span_margin"], 1.2)
        self.assertTrue(first["qa.base.aligned"])
        self.assertFalse(first["qa.v2.aligned"])
        self.assertFalse(first["qa.v2.present"])
        self.assertEqual(first["qa.v2.span_margin"], -4.0)
        self.assertTrue(one[1]["qa.v2.present"])

    def test_numeric_comparison_is_a_feature_without_rewriting_spelling(self):
        row = {"chat_id": "008", "vertical": "Goods", "messages": [
            {"side": False, "text": "За 12,5К заберу."},
            {"side": True, "text": "За 20 тысяч отдам."},
            {"side": False, "text": "То есть 12 500 рублей. Максимум 13 тысяч."}]}
        candidates = [candidate(row, 0, "12,5К"),
                      candidate(row, 2, "12 500 рублей"),
                      candidate(row, 2, "13 тысяч")]
        features = candidate_features(row, candidates, [])
        first, second, third = features
        self.assertTrue(all(f["numeric_known"] for f in (first, second, third)))
        self.assertEqual(first["numeric_rank"], second["numeric_rank"])
        self.assertLess(second["numeric_rank"], third["numeric_rank"])
        self.assertEqual(first["same_numeric_after"], 1)
        self.assertEqual(second["same_numeric_before"], 1)
        self.assertEqual([c["text"] for c in candidates], ["12,5К", "12 500 рублей", "13 тысяч"])

    def test_nonfinite_or_missing_qa_values_do_not_reach_classifier(self):
        row = {"chat_id": "009", "vertical": "Services", "messages": [
            {"side": False, "text": "Бюджет 500 рублей."}]}
        c = candidate(row, 0, "500 рублей", {"base": {"span_margin": float("nan"),
                                                      "start_margin": float("inf")}})
        structure = candidate_features(row, [c], ["base", "new_model"])[0]
        numeric = [v for v in structure.values() if isinstance(v, (int, float))]
        self.assertTrue(all(math.isfinite(v) for v in numeric))
        self.assertEqual(structure["qa.base.span_margin"], -4)
        self.assertFalse(structure["qa.new_model.aligned"])

    def test_hist_fit_skips_unavailable_positive_and_returns_literal_candidates(self):
        rows, candidates = [], []
        for i in range(80):
            row = {"chat_id": str(i), "vertical": "Goods", "target": "12,5К" if i % 2 else NONE,
                   "messages": [{"side": False, "text": "За 12,5К заберу. Или за 13 000 рублей?"}]}
            rows.append(row)
            candidates.append([candidate(row, 0, "12,5К", {"base": qa(15)}),
                               candidate(row, 0, "13 000 рублей", {"base": qa(-5)})])
        unavailable = {"chat_id": "missing", "vertical": "Goods", "target": "99 тысяч",
                       "messages": [{"side": False, "text": "За 12,5К заберу. Максимум 99 тысяч."}]}
        row_candidates = [candidate(unavailable, 0, "12,5К", {"base": qa(4)})]
        model = CandidateReranker(["base"], threads=4).fit(
            rows+[unavailable], candidates+[row_candidates])
        self.assertEqual(model.fit_report["positive_chats_skipped"], 1)
        self.assertEqual(model.fit_report["examples"], 160)
        self.assertEqual(model.fit_report["positive_candidates"], 40)
        texts, scores = model.predict_raw(rows, candidates)
        self.assertEqual(len(texts), 80)
        self.assertTrue(all(text in {c["text"] for c in cs} for text, cs in zip(texts, candidates)))
        self.assertTrue(all(math.isfinite(score) and 0 <= score <= 1 for score in scores))
        # Skipping on fit does not remove a hard positive from evaluation.
        text, score = model.predict_raw([unavailable], [row_candidates])
        result = evaluate([unavailable], text)["verticals"]["Goods"]
        self.assertEqual(result["gold"], 1)
        self.assertEqual(result["correct"], 0)
        empty_text, empty_score = model.predict_raw([unavailable], [[]])
        self.assertEqual(empty_text, [NONE])
        self.assertLess(empty_score[0], -1e20)
