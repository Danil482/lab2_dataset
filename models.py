from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from features_lab import text_view, scaled_numeric
from kairos_outreach.metric import campaign_counts, within_campaign_auc_ci
from baseline import SETTINGS

NAMES = {
    "baseline": "Course baseline",
    "style": "Activity + style",
    "profile": "Extended profiles",
    "search": "BM25 + graph",
    "logit": "Logistic regression",
    "svm": "Linear SVM",
    "knn": "Text neighbours",
    "forest": "Random forest",
    "sample": "Matched forest",
    "fusion": "Reciprocal rank fusion",
}

REGULAR = dict(max_iter=180, learning_rate=.035, max_leaf_nodes=7, min_samples_leaf=85,
               l2_regularization=2., early_stopping=False, random_state=42)


def match_rows(y, campaign, rng):
    result = []
    for c in np.unique(campaign):
        ids = np.flatnonzero(campaign == c)
        pos, neg = ids[y[ids] == 1], ids[y[ids] == 0]
        if len(pos) and len(neg):
            result.extend(pos)
            result.extend(rng.choice(neg, min(len(neg), 2 * len(pos)), replace=False))
    return np.asarray(result, dtype=int)


def matched_forest(x, y, campaign, predict, repeats=16):
    rng = np.random.default_rng(42)
    out = np.zeros(len(predict))
    for j in range(repeats):
        ids = match_rows(y, campaign, rng)
        model = RandomForestClassifier(n_estimators=36, max_features=.35, min_samples_leaf=12,
                                       n_jobs=3, random_state=42+j)
        out += model.fit(x[ids], y[ids]).predict_proba(predict)[:, 1]
    return out / repeats


def text_neighbours(X, train, test, campaign, y, k=45):
    c = np.asarray(campaign)
    score = np.full(len(test), np.mean(y))
    for key in np.unique(c[test]):
        a, b = np.flatnonzero(c[train] == key), np.flatnonzero(c[test] == key)
        if not len(a):
            continue
        ref = X[train[a]].T
        for start in range(0, len(b), 128):
            idx = b[start:start+128]
            sim = (X[test[idx]] @ ref).toarray()
            top = np.argpartition(-sim, min(k, len(a))-1, axis=1)[:, :k]
            w = np.take_along_axis(sim, top, axis=1)
            score[idx] = ((w * y[a[top]]).sum(1) + y[a].mean()) / (w.sum(1) + 1)
    return score


def rrf(pred, groups, members=("profile", "forest", "logit"), constant=60):
    ranks = pred[list(members)].groupby(groups).rank(method="average", ascending=False)
    return (1. / (constant + ranks)).sum(axis=1)


def fit_score(source, train, test, text=None):
    key = source.keys
    train, test = np.asarray(train), np.asarray(test)
    if not key.split.iloc[train].eq("train").all():
        raise ValueError("Only train labels can be used to fit a model")
    if set(key.person.iloc[train]) & set(key.person.iloc[test]):
        raise ValueError("Person overlap")
    if key.split.iloc[test].nunique() != 1:
        raise ValueError("Do not pool splits for rank fusion")
    y = key.label.iloc[train].to_numpy(dtype=int)
    c = key.campaign.to_numpy()
    view = text if text is not None else text_view(source, train)
    search = pd.concat([source.people, view.links], axis=1)
    pred = pd.DataFrame(index=test)
    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=4, user_api="openmp"):
        for name, x in [("baseline", source.base), ("style", source.style),
                        ("profile", source.people), ("search", search)]:
            model = HistGradientBoostingClassifier(**(SETTINGS if name == "baseline" else REGULAR))
            pred[name] = model.fit(x.iloc[train], y).predict_proba(x.iloc[test])[:, 1]
        numeric = scaled_numeric(source.people, train)
        enc = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(c[train, None])
        design = sparse.hstack([numeric, enc.transform(c[:, None])*3], format="csr")
        logit = LogisticRegression(C=.08, max_iter=500, solver="lbfgs")
        pred["logit"] = logit.fit(design[train], y).decision_function(design[test])
        combined = sparse.hstack([design, view.tokens * 2], format="csr")
        svm = LinearSVC(C=.012, class_weight="balanced", dual=True, random_state=42,
                        max_iter=5000, tol=1e-4)
        pred["svm"] = svm.fit(combined[train], y).decision_function(combined[test])
        pred["knn"] = text_neighbours(view.tokens, train, test, c, y)
        filled = search.fillna(search.iloc[train].median()).fillna(0).to_numpy(np.float32)
        forest = RandomForestClassifier(n_estimators=420, min_samples_leaf=32,
                                        max_features=.35, random_state=42, n_jobs=3)
        pred["forest"] = forest.fit(filled[train], y).predict_proba(filled[test])[:, 1]
        pred["sample"] = matched_forest(filled[train], y, c[train], filled[test])
        pred["fusion"] = rrf(pred, c[test])
    if not np.isfinite(pred.to_numpy()).all():
        raise ValueError("Invalid prediction")
    return pred.round(12)


def validation(keys, pred):
    val = keys.iloc[pred.index]
    if not val.split.eq("val").all() or len(val) != keys.split.eq("val").sum() or not pred.index.is_unique:
        raise ValueError("Selection requires exactly the validation partition")
    records = []
    for name in NAMES:
        auc, lo, hi, n = within_campaign_auc_ci(val.label, pred[name], val.campaign)
        records.append((name, auc, lo, hi, n))
    table = pd.DataFrame(records, columns=["method", "val_auc", "lo", "hi", "campaigns"]).set_index("method")
    table["vs_baseline"] = table.val_auc - table.at["baseline", "val_auc"]
    return table


def grouped_training_check(source, folds=3):
    key = source.keys
    ids = np.flatnonzero(key.split == "train")
    groups = key.person.iloc[ids].to_numpy()
    rows = []
    for j, (a, b) in enumerate(GroupKFold(n_splits=folds).split(ids, groups=groups), 1):
        train, hold = ids[a], ids[b]
        pred = fit_score(source, train, hold)
        eval_rows = key.iloc[hold]
        for name in NAMES:
            g = campaign_counts(eval_rows.label, pred[name], eval_rows.campaign)
            rows.append((j, name, g.concordant.sum(), g.twos.sum()))
    raw = pd.DataFrame(rows, columns=["fold", "method", "wins", "comparisons"])
    raw["auc"] = raw.wins / raw.comparisons
    grouped = raw.groupby("method")[["wins", "comparisons"]].sum()
    return raw, (grouped.wins / grouped.comparisons).rename("train_oof")
