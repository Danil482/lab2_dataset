"""Focused checks of the metric, feature exclusions and training-only preprocessing."""

import unittest

import numpy as np
import pandas as pd

from kairos_outreach.metric import within_campaign_auc
from lab2.data import CATEGORIES, KEYS, clean, post_features
from lab2.experiment import CONFIGS, columns, numeric_preprocessor, percentile_scores


class ProtocolTests(unittest.TestCase):
    def test_metric_ignores_campaign_constant(self):
        y = [0,1,0,1]; campaign = ["a","a","b","b"]; score = np.array([0.1,0.9,0.8,0.2])
        self.assertEqual(within_campaign_auc(y,score,campaign),0.5)
        self.assertEqual(within_campaign_auc(y,score+np.array([100,100,-100,-100]),campaign),0.5)
        self.assertEqual(within_campaign_auc(y,np.ones(4),campaign),0.5)

    def test_no_identity_or_outcome_predictors(self):
        cache = dict(baseline_columns=["followers_log"],numeric_columns=["followers_log","message_len"])
        for config in CONFIGS.values():
            self.assertFalse(set(columns(cache,config)) & set(KEYS))
        self.assertFalse(set(CATEGORIES) & set(KEYS))

    def test_other_authors_engagement_is_not_own_history(self):
        own = dict(author={"code":"a"},text="hello",totalReactionCount=2,postedDateTimestamp=1)
        repost = dict(author={"code":"b"},text="another",totalReactionCount=999,postedDateTimestamp=2)
        before = post_features([own,repost],"a")
        repost["totalReactionCount"] = 999999
        after = post_features([own,repost],"a")
        self.assertEqual(before,after)
        self.assertEqual(after["post_text"],"hello")

    def test_numbered_identity_tags_removed(self):
        self.assertEqual(clean("Hi ⟨AUTHOR_42⟩ at ⟨ORG_9⟩"),"Hi at")

    def test_preprocessing_fits_training_only(self):
        train = pd.DataFrame(dict(followers_log=[1.0,3.0,np.nan],lead_country=["a","a","b"]))
        validation = pd.DataFrame(dict(followers_log=[1000000.0],lead_country=["unseen"]))
        prep = numeric_preprocessor(["followers_log","lead_country"]).fit(train)
        before = prep.named_transformers_["numeric"][0].statistics_.copy()
        prep.transform(validation)
        np.testing.assert_equal(before,[2.0])
        np.testing.assert_equal(prep.named_transformers_["numeric"][0].statistics_,before)
        self.assertNotIn("unseen",prep.named_transformers_["categorical"].categories_[0])

    def test_percentiles_use_only_the_supplied_campaign_rows(self):
        frame = pd.DataFrame(dict(campaign=["a","b","a","b"]),index=[2,4,8,10])
        np.testing.assert_equal(percentile_scores(frame,[1,5,3,2]),[0.5,1.0,1.0,0.5])


if __name__ == "__main__": unittest.main()
