import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from baseline import SETTINGS

from .audience import list_graph, segment_scores
from .features import Features
from .ranking import fit_listwise, fit_pairwise, rank_matrix


@threadpool_limits.wrap(limits=1)
def predict_baseline(pairs, numeric):
    train = pairs.split == "train"
    target = pairs.split.isin(["val", "test"])
    model = HistGradientBoostingClassifier(**SETTINGS)
    model.fit(numeric.loc[train], pairs.label.loc[train])
    scores = model.predict_proba(numeric.loc[target])[:, 1]
    return pairs.loc[target, ["pair"]].assign(score=scores)


def boost(data, labels, target, weights, *, trees, leaves, min_leaf, penalty):
    model = HistGradientBoostingClassifier(
        max_iter=trees,
        max_leaf_nodes=leaves,
        min_samples_leaf=min_leaf,
        l2_regularization=penalty,
        learning_rate=.06,
        early_stopping=False,
        random_state=42,
    )
    model.fit(data.loc[labels.index], labels, sample_weight=weights)
    return model.decision_function(data.loc[target])


def model_scores(pairs, features, fit, target):
    train = pairs.loc[fit]
    if not train.split.eq("train").all() or not train.label.isin([0, 1]).all():
        raise ValueError("Only training labels are allowed")
    if pairs.person.loc[target].isin(train.person).any():
        raise ValueError("Person leakage")

    graph = list_graph(pairs, features.leads, fit)
    numeric = rank_matrix(pairs, features, graph, fit)
    with_text = sparse.hstack([numeric, features.embeddings * 4], format="csr")
    pair_weights = fit_pairwise(with_text[fit], train, penalty=20)
    list_weights = fit_listwise(numeric[fit], train)

    scores = pd.DataFrame(index=target)
    scores["pairwise"] = with_text[target] @ pair_weights
    scores["listwise"] = numeric[target] @ list_weights

    single = pd.concat([features.leads, features.profiles, features.plans], axis=1).astype(float)
    full = pd.concat([single, features.history, graph.stats], axis=1).astype(float)
    weights = graph.stats.list_size.loc[fit].to_numpy() ** .25
    weights = weights / weights.mean()

    scores["fine"] = boost(
        full, train.label, target, weights, trees=100, leaves=15, min_leaf=18, penalty=1
    )
    scores["smooth"] = boost(
        full, train.label, target, weights, trees=85, leaves=10, min_leaf=60, penalty=3
    )
    scores["single"] = boost(
        single, train.label, target, np.ones(len(train)), trees=140, leaves=10, min_leaf=45, penalty=1
    )
    scores["group"], scores["deficit"] = segment_scores(pairs, features, graph, fit, target)

    personal = HistGradientBoostingClassifier(**SETTINGS)
    personal.fit(features.personal.loc[fit], train.label)
    scores["personal"] = personal.decision_function(features.personal.loc[target])
    return scores


def combine_scores(pairs, scores, activity):
    rows = pairs.loc[scores.index]
    ranks = scores.groupby([rows.split, rows.campaign]).rank(pct=True) - .5
    personal = (ranks.single + ranks.personal) / 2
    ranking = (ranks.pairwise + ranks.listwise) / 2
    disagreement = ranks.pairwise - ranks.listwise
    agreement = np.sign(ranking) * (ranking.abs() - disagreement.abs() / 2).clip(lower=0)

    initial = ranks.fine + ranking + 4 * agreement ** 3
    initial = initial + .75 * personal + .5 * (scores.group + scores.deficit)

    personal_gap = personal - ranking
    list_gap = ranks.listwise - ranks.fine
    differences = np.column_stack([
        ranks.smooth - ranks.fine,
        disagreement,
        ranks.single - ranks.personal,
        personal_gap,
        agreement - ranking,
        activity * personal_gap.to_numpy()[:, None],
        activity * list_gap.to_numpy()[:, None],
    ])
    return initial.to_numpy(), differences


def fit_correction(pairs, features, train):
    folds = GroupKFold(n_splits=3, shuffle=True, random_state=42)
    groups = pairs.person.loc[train]
    estimates, differences, answers = [], [], []

    for fold, (left, right) in enumerate(folds.split(train, groups=groups)):
        print(f"Training fold {fold + 1} of 3", flush=True)
        fit = train[left]
        held = train[right]
        scores = model_scores(pairs, features, fit, held)
        initial, gaps = combine_scores(pairs, scores, features.engagement[held])
        estimates.append(initial)
        differences.append(gaps)

        labels = pairs.loc[held, ["label", "campaign"]].copy()
        labels["campaign"] = labels.campaign + "_" + str(fold)
        answers.append(labels)

    return fit_pairwise(
        np.vstack(differences),
        pd.concat(answers, ignore_index=True),
        penalty=32,
        offset=2 * np.concatenate(estimates),
    )


@threadpool_limits.wrap(limits=1)
def predict(pairs, features: Features):
    train = np.flatnonzero(pairs.split == "train")
    target = np.flatnonzero(pairs.split.isin(["val", "test"]))
    correction = fit_correction(pairs, features, train)

    print("Training on the full training split", flush=True)
    scores = model_scores(pairs, features, train, target)
    initial, gaps = combine_scores(pairs, scores, features.engagement[target])
    final = initial + .25 * (gaps @ correction)
    if not np.isfinite(final).all():
        raise ValueError("Invalid predictions")
    return pairs.loc[target, ["pair"]].assign(score=final)
