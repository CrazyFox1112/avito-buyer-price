import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from core import NONE, write_predictions
from solve import combine, qa_predictions
from validate_submission import validate


class SolutionTests(unittest.TestCase):
    def test_category_choice(self):
        rows = [{"vertical": v} for v in ("Services", "Transport", "Goods", "Realty")]
        preds = {m: [m] * len(rows) for m in ("base", "modern", "ranker")}
        self.assertEqual(combine(rows, preds), ["base", "ranker", "modern", "base"])

    def test_rejection_threshold_and_empty_candidates(self):
        rows = [{"vertical": v} for v in ("Realty", "Services", "Goods")]
        item = {"text": "2,5к", "qa": {"base": {"is_top1": True, "span_margin": -2}}}
        result = qa_predictions(rows, [[item], [item], []], "base", {"global": 0, "Realty": -2})
        self.assertEqual(result, ["2,5к", NONE, NONE])

    def test_seller_only_price_fails_validation(self):
        rows = [{"vertical": "Goods", "chat_id": "007",
                 "messages": [{"text": "750", "side": True}, {"text": "600", "side": False}]}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "answer.csv"
            write_predictions(rows, ["750"], path)
            with self.assertRaisesRegex(ValueError, "buyer substring"):
                validate(rows, path)
            write_predictions(rows, ["600"], path)
            self.assertEqual(validate(rows, path)["literal_buyer_spans_checked"], 1)
