import csv
import tempfile
import unittest
from pathlib import Path

from core import NONE, apply_threshold, best_threshold, evaluate, extract_candidates, write_predictions


class CoreTests(unittest.TestCase):
    def test_official_metric_example(self):
        gold = ["13 тысяч", NONE, "8.5к", "шесть сотен", NONE]
        pred = ["13 тысяч", "1 лям", "8к", NONE, NONE]
        rows = [{"target": x, "vertical": "Goods"} for x in gold]
        # Different category sizes must not change their equal macro weights.
        rows += [{"target": "100", "vertical": "Transport"},
                 {"target": "200", "vertical": "Realty"},
                 {"target": "300", "vertical": "Realty"},
                 {"target": "400", "vertical": "Services"},
                 {"target": "500", "vertical": "Services"}]
        pred += ["100", "200", "350", "400", "550"]
        metric = evaluate(rows, pred)
        result = metric["verticals"]["Goods"]
        self.assertEqual((result["correct"], result["predicted"], result["gold"]), (1, 3, 3))
        self.assertAlmostEqual(result["f1"], 1/3)
        self.assertAlmostEqual(metric["macro_f1"], (1/3+1+.5+.5)/4)

    def test_exact_string_instead_of_numeric_equality(self):
        row = {"target": "12,5к", "vertical": "Transport"}
        result = evaluate([row], ["12500"])["verticals"]["Transport"]
        self.assertEqual((result["correct"], result["predicted"], result["gold"]), (0, 1, 1))

    def test_literal_buyer_spans(self):
        row = {"messages": [{"side": False, "text": "За 12,5к заберу. Максимум пять тысяч рублей?"},
                            {"side": True, "text": "14 тысяч"}]}
        candidates = extract_candidates(row)
        texts = {c["text"] for c in candidates}
        self.assertIn("12,5к", texts)
        self.assertIn("пять тысяч рублей", texts)
        self.assertNotIn("14 тысяч", texts)
        for c in candidates:
            self.assertEqual(row["messages"][c["message"]]["text"][c["start"]:c["end"]], c["text"])

    def test_csv_round_trip(self):
        rows = [{"chat_id": "007"}, {"chat_id": "008"}]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"answer.csv"
            write_predictions(rows, ["12,5к", NONE], path)
            self.assertIn('007,"12,5к"', path.read_text(encoding="utf-8"))
            with path.open(encoding="utf-8", newline="") as f:
                self.assertEqual(list(csv.DictReader(f))[0]["chat_id"], "007")

    def test_threshold_uses_exact_matches_and_ties(self):
        rows = [{"target": "100", "vertical": "Goods"},
                {"target": NONE, "vertical": "Goods"},
                {"target": "200", "vertical": "Goods"}]
        texts, scores = ["100", "10", "200"], [.9, .8, .8]
        threshold = best_threshold(rows, texts, scores)
        predictions = apply_threshold(rows, texts, scores, {"global": threshold})
        self.assertEqual(predictions, texts)
        self.assertEqual(evaluate(rows, predictions)["verticals"]["Goods"]["f1"], .8)


if __name__ == "__main__":
    unittest.main()
