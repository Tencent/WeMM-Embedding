import math
import unittest

from src.utils.eval_utils import RankingMetrics


class RepeatedPredictionTest(unittest.TestCase):
    def test_repeated_only_hit_does_not_exceed_one(self):
        metrics = RankingMetrics(["map", "ndcg", "precision", "recall"], k_list=[2])
        case = {"prediction": ["a", "a"], "label": ["a"], "rel_scores": None}
        scores = metrics.evaluate([case])
        self.assertEqual(scores["map@2"], 1.0)
        self.assertEqual(scores["ndcg_linear@2"], 1.0)
        self.assertEqual(scores["ndcg_exponential@2"], 1.0)
        self.assertEqual(scores["precision@2"], 0.5)
        self.assertEqual(scores["recall@2"], 1.0)

    def test_repeated_labels_keep_their_relevance_scores(self):
        metrics = RankingMetrics(["ndcg", "recall"], k_list=[1, 2])
        case = {"prediction": ["b", "a"], "label": ["a", "a", "b"], "rel_scores": [1, 1, 2]}
        scores = metrics.evaluate([case])
        self.assertEqual(scores["recall@1"], 0.5)
        self.assertEqual(scores["ndcg_linear@2"], 1.0)
        self.assertEqual(scores["ndcg_exponential@2"], 1.0)

        with self.assertRaises(ValueError):
            metrics.evaluate([{**case, "rel_scores": [1, 2]}])

    def test_repeats_keep_their_rank_without_earning_gain(self):
        metrics = RankingMetrics(["map", "ndcg"], k_list=[2, 3])
        case = {"prediction": ["a", "a", "b"], "label": ["a", "b"], "rel_scores": [2, 1]}
        scores = metrics.evaluate([case])
        self.assertEqual(scores["map@2"], 0.5)
        self.assertAlmostEqual(scores["map@3"], (1 + 2 / 3) / 2)
        for form, gain in [("linear", 2), ("exponential", 3)]:
            ideal = gain + 1 / math.log2(3)
            self.assertAlmostEqual(scores[f"ndcg_{form}@2"], gain / ideal)
            self.assertAlmostEqual(scores[f"ndcg_{form}@3"], (gain + 0.5) / ideal)
