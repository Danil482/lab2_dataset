import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from baseline import SETTINGS
from kairos_outreach.metric import campaign_counts
from signals import KEYS


def candidates(base, activity, calendar, semantic):
    baseline = base.drop(columns=KEYS)
    with_activity = pd.concat([baseline, activity], axis=1)
    history = pd.concat([with_activity, calendar], axis=1)
    similarities = semantic.filter(like="semantic_")
    return {
        "Reference": baseline,
        "Compact": baseline,
        "Activity": with_activity,
        "Pairwise": with_activity,
        "Balanced": with_activity,
        "Shallow": with_activity,
        "Semantic": pd.concat([with_activity, similarities], axis=1),
        "All": pd.concat([with_activity, semantic], axis=1),
        "Dates": pd.concat([baseline, calendar], axis=1),
        "History": history,
        "Joint": pd.concat([history, similarities], axis=1),
    }


def predict(keys, tables, train, held, names=None):
    names = list(tables) + ["Blend"] if names is None else names
    blend = ["History", "Semantic", "Joint", "Reference"]
    wanted = set(names)
    if "Blend" in wanted:
        wanted.update(blend)
    pred = {
        key: fit(key, frame, keys, train, held) for key, frame in tables.items() if key in wanted
    }
    if "Blend" in names:
        p = np.clip(np.stack([pred[k] for k in blend]), 1e-10, 1 - 1e-10)
        log_odds = np.log(p) - np.log1p(-p)
        pred["Blend"] = log_odds.mean(axis=0)
    return {name: pred[name] for name in names}


def fit(kind, table, keys, tr, va):
    x, y = table.iloc[tr], keys.label.iloc[tr]
    hold = table.iloc[va]
    if kind == "Reference":
        model = HistGradientBoostingClassifier(**SETTINGS).fit(x, y)
        return model.predict_proba(hold)[:, 1]
    params = dict(
        depth=4,
        iterations=200,
        learning_rate=0.05,
        l2_leaf_reg=5,
        random_seed=42,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    )
    if kind == "Pairwise":
        campaigns = keys.campaign.iloc[tr].to_numpy()
        order = np.argsort(campaigns, kind="stable")
        model = CatBoostRanker(loss_function="PairLogit", **params)
        model.fit(x.iloc[order], y.iloc[order], group_id=campaigns[order])
        return model.predict(hold, thread_count=4)
    weights = None
    if kind == "Balanced":
        people = keys.person.iloc[tr]
        counts = people.map(people.value_counts())
        weights = 1 / np.sqrt(counts.to_numpy())
        weights /= weights.mean()
    if kind == "Shallow":
        params.update(depth=3, iterations=140)
    model = CatBoostClassifier(**params)
    return model.fit(x, y, sample_weight=weights).predict_proba(hold, thread_count=4)[:, 1]


def folds(keys):
    train = np.flatnonzero(keys.split.eq("train"))
    groups = keys.person.iloc[train]
    cv = GroupKFold(5, shuffle=True, random_state=42)
    for fit_idx, val_idx in cv.split(train, groups=groups):
        yield train[fit_idx], train[val_idx]


def validate(keys, tables):
    rows = []
    for i, (train, valid) in enumerate(folds(keys), 1):
        fold = keys.iloc[valid]
        if set(fold.person) & set(keys.person.iloc[train]):
            raise ValueError("A person appears in both training and validation")
        for name, score in predict(keys, tables, train, valid).items():
            counts = campaign_counts(fold.label, score, fold.campaign)
            n = int(counts.twos.sum())
            points = float(counts.concordant.sum())
            auc = points / n
            rows.append([name, i, n, points, auc])
            print(name, i, round(auc, 5), flush=True)
    return pd.DataFrame(rows, columns=["model", "fold", "comparisons", "points", "auc"])


def shortlist(cv):
    totals = cv.groupby("model")[["comparisons", "points"]].sum()
    scores = (totals.points / totals.comparisons).sort_values(ascending=False, kind="stable")
    return scores.drop("Reference").head(2).index.tolist(), scores.to_dict()
