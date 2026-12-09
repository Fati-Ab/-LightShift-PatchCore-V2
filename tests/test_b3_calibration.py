"""Unit and reproducible synthetic coverage checks for B3 calibration."""

import json
import math
import unittest

import numpy as np

from src.b3_calibration import (
    conformal_order_rank,
    conformal_predict,
    conformal_threshold,
    json_safe_threshold,
)


class ConformalRankTests(unittest.TestCase):
    def test_required_finite_sample_ranks(self):
        self.assertEqual(conformal_order_rank(50, 0.05), 49)
        self.assertEqual(conformal_order_rank(20, 0.05), 20)
        self.assertEqual(conformal_order_rank(19, 0.05), 19)
        self.assertEqual(conformal_order_rank(5, 0.05), 6)
        self.assertEqual(conformal_order_rank(1, 0.05), 2)

    def test_float_rounding_does_not_change_rank(self):
        for n, expected in [(20, 20), (19, 19), (5, 6), (1, 2)]:
            self.assertEqual(conformal_order_rank(n, 0.05), expected)
        self.assertEqual(conformal_order_rank(19, "0.05"), 19)

    def test_invalid_sample_size_and_alpha(self):
        for n in (-1, 1.5, True, None):
            with self.subTest(n=n), self.assertRaises(ValueError):
                conformal_order_rank(n, 0.05)
        for alpha in (0, 1, -0.01, 1.01, math.nan, math.inf, True, "bad"):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                conformal_order_rank(10, alpha)


class ConformalThresholdTests(unittest.TestCase):
    def test_exact_thresholds_for_required_sample_sizes(self):
        self.assertEqual(conformal_threshold(np.arange(1, 51), 0.05), 49.0)
        self.assertEqual(conformal_threshold(np.arange(1, 21), 0.05), 20.0)
        self.assertEqual(conformal_threshold(np.arange(1, 20), 0.05), 19.0)
        self.assertTrue(math.isinf(conformal_threshold(np.arange(1, 6), 0.05)))
        self.assertTrue(math.isinf(conformal_threshold([7.0], 0.05)))
        self.assertTrue(math.isinf(conformal_threshold([], 0.05)))

    def test_unsorted_scores_ties_and_input_immutability(self):
        scores = np.array([5.0, 2.0, 4.0, 1.0, 3.0])
        original = scores.copy()
        # n=5 has rank 6, so test a larger sample where the selected rank is finite.
        values = np.array([8.0, 2.0, 4.0, 1.0, 6.0, 3.0, 5.0, 7.0, 9.0, 0.0])
        values_original = values.copy()
        self.assertEqual(conformal_threshold(values, 0.2), 8.0)
        self.assertTrue(np.array_equal(values, values_original))
        self.assertTrue(np.array_equal(scores, original))
        tied = np.full(20, 3.25)
        self.assertEqual(conformal_threshold(tied, 0.05), 3.25)

    def test_invalid_scores(self):
        for scores in ([math.nan], [math.inf], [-math.inf], [[1.0, 2.0]], [1 + 2j]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                conformal_threshold(scores, 0.05)
        with self.assertRaises(ValueError):
            conformal_threshold([1.0], math.nan)

    def test_strict_decision_at_threshold(self):
        result = conformal_predict([1.99, 2.0, 2.01], 2.0)
        self.assertEqual(result.tolist(), [False, False, True])
        self.assertEqual(conformal_predict([1.0], math.inf).tolist(), [False])

    def test_json_serialization_of_infinite_threshold(self):
        record = {
            "threshold": json_safe_threshold(math.inf),
            "threshold_is_infinite": True,
        }
        serialized = json.dumps(record, allow_nan=False)
        self.assertEqual(json.loads(serialized), {
            "threshold": None,
            "threshold_is_infinite": True,
        })
        self.assertEqual(json_safe_threshold(1.25), 1.25)
        with self.assertRaises(ValueError):
            json_safe_threshold(math.nan)

    def test_reproducibility(self):
        scores = np.random.default_rng(42).normal(size=50)
        self.assertEqual(
            conformal_threshold(scores, 0.05),
            conformal_threshold(scores.copy(), 0.05),
        )

    def test_exchangeable_monte_carlo_marginal_coverage(self):
        rng = np.random.default_rng(20261208)
        n, repetitions = 50, 5000
        samples = rng.standard_normal((repetitions, n + 1))
        rank = conformal_order_rank(n, 0.05)
        thresholds = np.partition(samples[:, :n], rank - 1, axis=1)[:, rank - 1]
        empirical_fpr = np.mean(samples[:, n] > thresholds)
        # Monte Carlo tolerance around the conservative finite-sample guarantee.
        self.assertLessEqual(empirical_fpr, 0.05 + 0.012)

    def test_post_calibration_distribution_drift_breaks_coverage(self):
        rng = np.random.default_rng(20261209)
        calibration = rng.standard_normal(50)
        threshold = conformal_threshold(calibration, 0.05)
        shifted_test = rng.normal(loc=1.5, scale=1.0, size=20000)
        shifted_fpr = np.mean(shifted_test > threshold)
        self.assertGreater(shifted_fpr, 0.20)
        self.assertGreater(shifted_fpr, 0.05 + 0.10)


if __name__ == "__main__":
    unittest.main()
