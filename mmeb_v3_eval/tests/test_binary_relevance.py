import math
import unittest

from src.utils.eval_utils import RankingMetrics


class BinaryRelevanceTest(unittest.TestCase):
    def test_omitted_scores_use_binary_relevance(self):
        metrics = RankingMetrics(["ndcg"], k_list=[1, 2])
        case = {"prediction": ["b", "a"], "label": ["a"]}
        scores = metrics.evaluate([case])
        self.assertEqual(scores, metrics.evaluate([{**case, "rel_scores": None}]))
        for form in ("linear", "exponential"):
            self.assertEqual(scores[f"ndcg_{form}@1"], 0.0)
            self.assertAlmostEqual(scores[f"ndcg_{form}@2"], 1 / math.log2(3))

    def test_explicit_relevance_still_controls_scoring(self):
        metrics = RankingMetrics(["ndcg"], k_list=[1])
        case = {"prediction": ["b"], "label": ["a", "b"], "rel_scores": [2, 1]}
        scores = metrics.evaluate([case])
        self.assertEqual(scores["ndcg_linear@1"], 0.5)
        self.assertAlmostEqual(scores["ndcg_exponential@1"], 1 / 3)
        with self.assertRaises(ValueError):
            metrics.evaluate([{**case, "rel_scores": []}])
