import unittest

import numpy as np
import pandas as pd

from solution.predict import campaign_pairs


class CampaignPairIndexTests(unittest.TestCase):
    def test_pairs_use_global_train_rows_and_same_campaign_labels(self):
        pairs = pd.DataFrame({
            "campaign": ["A", "B", "A", "B", "A", "A"],
            "label": [0, 0, 1, 1, 0, 1],
            "split": ["train", "val", "train", "val", "test", "train"],
        })
        train_indices = np.array([0, 2, 5])

        positive, negative = campaign_pairs(
            pairs, train_indices, seed=7, negatives_per_positive=10
        )

        self.assertEqual(len(positive), 2)
        self.assertTrue(np.all(pairs.iloc[positive]["split"].to_numpy() == "train"))
        self.assertTrue(np.all(pairs.iloc[negative]["split"].to_numpy() == "train"))
        self.assertTrue(np.all(pairs.iloc[positive]["label"].to_numpy() == 1))
        self.assertTrue(np.all(pairs.iloc[negative]["label"].to_numpy() == 0))
        self.assertTrue(np.all(
            pairs.iloc[positive]["campaign"].to_numpy() ==
            pairs.iloc[negative]["campaign"].to_numpy()
        ))


if __name__ == "__main__":
    unittest.main()

class CampaignRelativeFeatureTests(unittest.TestCase):
    def test_relative_statistics_are_split_local(self):
        from solution.advanced import relative_features

        keys = pd.DataFrame({
            "campaign": ["A", "A", "A", "A"],
            "split": ["train", "train", "test", "test"],
        })
        frame = pd.DataFrame({
            "pair": ["p1", "p2", "p3", "p4"],
            "person": ["u1", "u2", "u3", "u4"],
            "campaign": ["A"] * 4,
            "split": keys["split"],
            "label": [0, 1, 0, 1],
            "feature": [1.0, 2.0, 100.0, 200.0],
        })

        result = relative_features(frame, keys)

        self.assertEqual(result["feature_rank"].tolist(), [0.5, 1.0, 0.5, 1.0])
        self.assertAlmostEqual(result["feature_z"].iloc[0], result["feature_z"].iloc[2])
        self.assertAlmostEqual(result["feature_z"].iloc[1], result["feature_z"].iloc[3])
