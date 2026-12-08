import unittest

import numpy as np
import torch

from src.b2_alignment import align_features, align_features_b2b, align_coral
from src.b2_b3_pipeline import VARIANTS
from src.b3_calibration import conformal_order_rank, conformal_threshold
from src.b3_pipeline import verified_splits
from src.b3_calibration import conformal_predict
from src.patchcore import create_anomaly_map


class B2B3PipelineTests(unittest.TestCase):
    def test_split_disjointness_and_counts(self):
        for category in ("bottle", "grid", "toothbrush"):
            groups = verified_splits(category)
            self.assertEqual(len(groups["target_b2"]), {"bottle": 20, "grid": 20, "toothbrush": 5}[category])
            self.assertEqual(len(groups["target_b3"]), {"bottle": 50, "grid": 50, "toothbrush": 19}[category])
            self.assertFalse({p.resolve() for p in groups["target_b2"]} & {p.resolve() for p in groups["target_b3"]})

    def test_expected_variants_and_conformal_rank(self):
        self.assertEqual(VARIANTS, ("b2_a", "b2_b", "b2_c"))
        self.assertEqual(conformal_order_rank(50, 0.05), 49)
        self.assertEqual(conformal_order_rank(19, 0.05), 19)
        self.assertEqual(conformal_threshold(np.arange(50), 0.05), 48.0)

    def test_low_variance_guards_b2a_b2b(self):
        x = torch.ones(1, 2, 3, 3)
        source = {"layer2": {"mean": torch.tensor([0., 0.]), "std": torch.ones(2)}}
        target = {"layer2": {"mean": torch.tensor([4., 4.]), "std": torch.tensor([0., 1.])}}
        a = align_features({"layer2": x}, source, target)["layer2"]
        b = align_features_b2b({"layer2": x}, source)["layer2"]
        self.assertTrue(torch.equal(a[:, 0], x[:, 0]))
        self.assertTrue(torch.equal(b, x))
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())

    def test_coral_alignment_is_finite_and_shape_preserving(self):
        x = torch.randn(1, 3, 4, 4)
        params = {"layer2": (torch.zeros(3), torch.ones(3), torch.eye(3))}
        result = align_coral({"layer2": x}, params)["layer2"]
        self.assertEqual(result.shape, x.shape)
        self.assertTrue(torch.isfinite(result).all())

    def test_b3_decision_does_not_change_fixed_score_or_map(self):
        patch_scores = np.arange(784, dtype=np.float32)
        score_before = float(patch_scores.max())
        map_before = create_anomaly_map(patch_scores).copy()
        decisions = conformal_predict(np.array([score_before]), 1000.0)
        self.assertFalse(bool(decisions[0]))
        self.assertEqual(float(patch_scores.max()), score_before)
        np.testing.assert_array_equal(create_anomaly_map(patch_scores), map_before)


if __name__ == "__main__":
    unittest.main()
