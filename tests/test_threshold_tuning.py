"""Small offline tests: python3 -m unittest discover -s tests -p test_threshold_tuning.py"""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "tune_thresholds", Path(__file__).resolve().parents[1] / "src/tune_thresholds.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ThresholdTests(unittest.TestCase):
    def test_separates_hits_below_default_cutoff(self):
        cutoff, _ = module.choose_threshold([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(cutoff, 0.3)
        self.assertEqual(module.evaluate([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4], cutoff)["f1_hit"], 1.0)

    def test_selection_matches_brute_force(self):
        rng = np.random.default_rng(42)
        y = np.array([0, 1] * 30)
        scores = np.round(rng.random(len(y)), 2)
        cutoff, _ = module.choose_threshold(y, scores)
        candidates = np.unique(scores)
        values = np.array([module.f1_score(y, scores >= t) for t in candidates])
        expected = max(candidates[values == values.max()])
        self.assertEqual(cutoff, expected)

    def test_rejects_one_class(self):
        with self.assertRaises(ValueError):
            module.choose_threshold([0, 0], [0.1, 0.2])

    def test_rejects_invalid_scores(self):
        for p in [[0.1, np.nan], [0.1, 1.1], [0.1]]:
            with self.assertRaises(ValueError):
                module.choose_threshold([0, 1], p)

    def test_constant_scores(self):
        cutoff, _ = module.choose_threshold([0, 0, 0, 1], [0.2] * 4)
        self.assertEqual(cutoff, 0.2)

    def test_split_membership_is_disjoint(self):
        df = pd.DataFrame({"hit": [0, 1] * 50, "game_url": np.arange(100)})
        train, validation, test = module.split_data(df)
        self.assertEqual([len(train), len(validation), len(test)], [64, 16, 20])
        self.assertEqual(test.game_url.tolist(), list(range(80, 100)))
        self.assertFalse(set(train.game_url) & set(validation.game_url))
        self.assertFalse(set(train.game_url) & set(test.game_url))

    def test_preprocessors_are_not_shared(self):
        models = list(module.make_models().values())
        self.assertIsNot(models[0].named_steps["preprocessor"], models[1].named_steps["preprocessor"])

    def test_auc_does_not_change_with_cutoff(self):
        y, p = [0, 0, 1, 1], [0.1, 0.4, 0.3, 0.7]
        a, b = module.evaluate(y, p, 0.5), module.evaluate(y, p, 0.3)
        self.assertEqual(a["roc_auc"], b["roc_auc"])
        self.assertEqual(a["average_precision"], b["average_precision"])


if __name__ == "__main__":
    unittest.main()
