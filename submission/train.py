"""Compare on validation. Save the choice before computing any test score."""

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from catboost import CatBoostClassifier
from baseline import SETTINGS
from kairos_outreach.metric import campaign_counts
from submission.features import ROOT, tabular, semantic

CANDIDATES = [
    "hist_base",
    "hist_followers",
    "hist_posts",
    "hist_fixed",
    "cat_base",
    "cat_fixed",
    "cat_extended",
    "cat_lexical",
    "cat_dense",
    "cat_hybrid",
    "ensemble",
]


def predict(train, target, sets, names):
    pred = {}
    needed = set(names)
    if "ensemble" in names:
        needed.update(["hist_fixed", "cat_hybrid"])
    for name in CANDIDATES[:-1]:
        if name not in needed:
            continue
        algo, key = name.split("_")
        cols = sets[key]
        if algo == "hist":
            model = HistGradientBoostingClassifier(**SETTINGS)
        else:
            model = CatBoostClassifier(
                depth=5,
                iterations=240,
                learning_rate=0.045,
                l2_leaf_reg=6,
                random_seed=42,
                thread_count=5,
                verbose=False,
                allow_writing_files=False,
            )
        model.fit(train[cols], train.label)
        pred[name] = model.predict_proba(target[cols])[:, 1]
    scores = pd.DataFrame(pred, index=target.index)
    if "ensemble" in names:
        ranks = scores[["hist_fixed", "cat_hybrid"]].groupby(target.campaign).rank(pct=True)
        scores["ensemble"] = ranks.mean(axis=1)
    assert np.isfinite(scores.values).all()
    return scores[names]


def masses(data, scores):
    groups = {k: campaign_counts(data.label, scores[k], data.campaign) for k in scores}
    result = pd.DataFrame({k: g.concordant for k, g in groups.items()})
    result["n"] = next(iter(groups.values())).twos
    return result
