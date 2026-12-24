from pathlib import Path
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from experiment import paired_interval
from features_lab import read_source, text_view
from kairos_outreach.metric import within_campaign_auc
from models import match_rows


def global_control(ids, y, rng):
    chosen = ids.copy()
    negative = y[ids] == 0
    chosen[negative] = rng.choice(np.flatnonzero(y == 0), int(negative.sum()), replace=False)
    return chosen


def check_sampling(source, view, repeats=16):
    key = source.keys
    train = np.flatnonzero(key.split == "train")
    val = np.flatnonzero(key.split == "val")
    if set(key.person.iloc[train]) & set(key.person.iloc[val]):
        raise ValueError("Person overlap")
    y = key.label.iloc[train].to_numpy(dtype=int)
    campaign = key.campaign.iloc[train].to_numpy()
    features = pd.concat([source.people, view.links], axis=1)
    x = features.fillna(features.iloc[train].median()).fillna(0).to_numpy(np.float32)
    matched_rng = np.random.default_rng(42)
    control_rng = np.random.default_rng(142)
    scores = np.zeros((2, len(val)))
    for j in range(repeats):
        ids = match_rows(y, campaign, matched_rng)
        control = global_control(ids, y, control_rng)
        assert np.array_equal(y[ids], y[control])
        assert len(np.unique(control)) == len(ids)
        for i, rows in enumerate([ids, control]):
            model = RandomForestClassifier(n_estimators=36, max_features=.35,
                                           min_samples_leaf=12, n_jobs=3, random_state=42+j)
            model.fit(x[train[rows]], y[rows])
            scores[i] += model.predict_proba(x[val])[:, 1]
    matched, pooled = np.round(scores / repeats, 12)
    d = key.iloc[val][["label", "campaign"]].assign(score=matched, baseline=pooled)
    delta = paired_interval(d)
    return pd.DataFrame([{
        "split": "val",
        "repeats": repeats,
        "matched_auc": within_campaign_auc(d.label, matched, d.campaign),
        "pooled_auc": within_campaign_auc(d.label, pooled, d.campaign),
        "matched_minus_pooled": delta["delta"],
        "lo": delta["lo"], "hi": delta["hi"],
    }])


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    data = read_source(Path(os.environ.get("KAIROS_DATA", root / "data")).expanduser())
    view = text_view(data, np.flatnonzero(data.keys.split == "train"))
    result = check_sampling(data, view)
    (root / "results").mkdir(exist_ok=True)
    result.to_csv(root / "results" / "sampling_check.csv", index=False)
    print(result.round(4).to_string(index=False))
