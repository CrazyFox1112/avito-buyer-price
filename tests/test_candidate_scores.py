import unittest
from unittest.mock import patch

import numpy as np

from candidate_scores import (MISSING_SCORE, Window, _candidate_from_context,
                              _decode_window, _score_candidate, score_candidates)
from neural import make_context


class CandidateScoresTests(unittest.TestCase):
    def test_offsets_point_to_original_buyer_message(self):
        row = {"vertical": "Goods", "messages": [
            {"side": True, "text": "За 14 тысяч отдам."},
            {"side": False, "text": "За 12,5К заберу."}]}
        context, buyers = make_context(row)
        a = context.index("12,5К")
        candidate = _candidate_from_context(row, buyers, a, a+len("12,5К"))
        self.assertEqual(candidate, {"message": 1, "start": 3, "end": 8, "text": "12,5К"})
        a = context.index("14 тысяч")
        self.assertIsNone(_candidate_from_context(row, buyers, a, a+len("14 тысяч")))

    def test_decoder_never_combines_two_buyer_messages(self):
        row = {"vertical": "Goods", "messages": [
            {"side": False, "text": "10"}, {"side": True, "text": "30"},
            {"side": False, "text": "20"}]}
        context, buyers = make_context(row)
        a, b = context.index("10"), context.index("20")
        window = Window(0, [(0, 0), (a, a+2), (b, b+2)], [-1, 0, 2],
                        np.array([0, 20, 1], dtype=np.float32),
                        np.array([0, 1, 20], dtype=np.float32))
        result = list(_decode_window(window, row, buyers))
        self.assertEqual({c["text"] for c, score in result}, {"10", "20"})
        self.assertEqual(max(score for c, score in result), 21)

    def test_windows_have_independent_endpoint_and_joint_maxima(self):
        candidate = {"message": 0, "start": 0, "end": 2, "text": "10"}
        windows = [Window(0, [(0, 0), (100, 102)], [-1, 0],
                          np.array([0, 10], dtype=np.float32), np.array([0, 1], dtype=np.float32)),
                   Window(0, [(0, 0), (100, 102)], [-1, 0],
                          np.array([0, 1], dtype=np.float32), np.array([0, 10], dtype=np.float32))]
        result = _score_candidate(candidate, 100, windows)
        self.assertTrue(result["aligned"])
        self.assertEqual((result["start_margin"], result["end_margin"], result["span_margin"]), (10, 10, 11))
        result = _score_candidate(dict(candidate, end=1), 100, windows)
        self.assertFalse(result["aligned"])
        self.assertEqual(result["span_margin"], MISSING_SCORE)

    def test_targets_cannot_change_candidate_generation_or_inputs(self):
        def fake_model(rows, spec, device, n_best):
            self.assertTrue(all("target" not in row for row in rows))
            return {"windows": [[] for _ in rows], "nbest": [[] for _ in rows],
                    "buyers": [make_context(row)[1] for row in rows]}
        row = {"chat_id": "007", "vertical": "Goods", "messages": [
            {"side": False, "text": "За 12,5К заберу."}]}
        with patch("candidate_scores._collect_model", side_effect=fake_model):
            one = score_candidates([dict(row, target="12,5К")], [{"name": "stub"}], device="cpu")
            two = score_candidates([dict(row, target="NONE")], [{"name": "stub"}], device="cpu")
        self.assertEqual(one, two)
        self.assertIn("12,5К", {c["text"] for c in one[0]})


if __name__ == "__main__":
    unittest.main()
