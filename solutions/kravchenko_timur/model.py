import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, ndtri

from .features import frequencies, matrices, text_scores


def conditional_loss(y, groups):
    positives = np.bincount(groups, weights=y)

    def objective(scores, dataset):
        maximum = np.full(len(positives), -np.inf)
        np.maximum.at(maximum, groups, scores)
        ex = np.exp(scores - maximum[groups])
        prob = ex / np.bincount(groups, weights=ex)[groups]
        expected = prob * positives[groups]
        return expected - y, expected * (1 - prob)

    return objective


def pairwise_loss(y, groups):
    left, right = [], []
    for group in np.unique(groups):
        pos = np.flatnonzero((groups == group) & (y == 1))
        neg = np.flatnonzero((groups == group) & (y == 0))
        left.append(np.repeat(pos, len(neg)))
        right.append(np.tile(neg, len(pos)))
    left, right = np.concatenate(left), np.concatenate(right)
    scale = y.sum() / len(left)

    def objective(scores, dataset):
        p = expit(scores[right] - scores[left])
        h = p * (1 - p)
        gradient = np.bincount(right, p, len(y)) - np.bincount(left, p, len(y))
        hessian = np.bincount(right, h, len(y)) + np.bincount(left, h, len(y))
        return scale * gradient, scale * hessian

    return objective


def tree_scores(train, score, y, extra, threads, seeds=(42,)):
    x, z = matrices(train, score, extra)
    groups = np.unique(train.campaign, return_inverse=True)[1]
    losses = ("binary", conditional_loss(y, groups), pairwise_loss(y, groups))
    predictions = []
    for seed in seeds:
        columns = []
        for loss, leaves, penalty in zip(losses, (4, 8, 8), (3, 10, 10)):
            params = {
                "objective": loss,
                "learning_rate": 0.05,
                "num_leaves": leaves,
                "min_data_in_leaf": 80,
                "lambda_l2": penalty,
                "feature_fraction": 0.85,
                "seed": seed,
                "verbosity": -1,
                "num_threads": threads,
                "force_col_wise": True,
            }
            model = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=150)
            columns.append(model.predict(z, raw_score=True, num_threads=threads))
        predictions.append(np.column_stack(columns))
    return np.mean(predictions, axis=0)


def combine(trees, text, campaigns, sizes):
    scores = pd.DataFrame(np.column_stack([trees, text]))
    binary, conditional, pairwise, words = scores.groupby(campaigns).rank().to_numpy().T
    vote = binary + conditional + np.where(sizes < 200, conditional, pairwise)
    return np.where(sizes <= 1000, (vote + words) / 4, vote / 3)


def reorder(score, large, cohort, pooled):
    fields = ["first_channel", "lead_email", "has_title", "has_industry", "has_country"]
    result = cohort.copy()
    for idx in score.groupby(["campaign", *fields]).indices.values():
        if not large[idx[0]] or len(idx) == 1:
            continue
        order = idx[np.argsort(pooled[idx])]
        slots = np.sort(cohort[idx])
        starts = np.r_[0, np.flatnonzero(np.diff(pooled[order])) + 1]
        lengths = np.diff(np.r_[starts, len(idx)])
        result[order] = np.repeat(np.add.reduceat(slots, starts) / lengths, lengths)
    return result


def rank_scores(train, score, y, sizes, local, threads):
    text = text_scores(train, score, y)
    campaigns = score.campaign.to_numpy()

    def vote(extra):
        return combine(tree_scores(train, score, y, extra, threads), text, campaigns, sizes)

    pooled = vote(None)
    cohort = np.where(sizes > 1000, vote(frequencies(train, score, transfer=True)), vote(local))
    base = reorder(score, sizes > 1000, cohort, pooled)
    targeted = train.campaign.map(train.campaign.value_counts()).le(1000)
    channel = np.empty((len(score), 3))
    for email in (True, False):
        fit = targeted & (train.first_channel.eq("email") == email)
        held = score.first_channel.eq("email") == email
        channel[held] = tree_scores(
            train[fit],
            score[held],
            y[fit],
            (local[0][fit], local[1][held]),
            threads,
            seeds=(42, 17, 91),
        )
    specialist = combine(channel, text, campaigns, sizes)
    ranks = pd.Series(np.where(sizes > 1000, base, (specialist + base) / 2)).groupby(campaigns)
    return ndtri((ranks.rank().to_numpy() - 0.5) / ranks.transform("size").to_numpy())


def media_adjustment(train, score, y, controls, block, availability=False):
    sample = block.reindex(train.person.unique())
    mean = sample.mean().astype(float)
    scale = sample.std().astype(float).replace(0, 1)
    features = ((block - mean) / scale).clip(-3, 3)
    if availability:
        features["has_video"] = 1.0
    x = features.reindex(train.person).fillna(0).to_numpy()
    z = features.reindex(score.person).fillna(0).to_numpy()
    design = np.asfortranarray(np.column_stack([controls, x]))
    groups = pd.factorize(train.campaign)[0]
    loss = conditional_loss(y, groups)
    penalty = 30.0

    def objective(beta):
        scores = design @ beta
        gradient, _ = loss(scores, None)
        normalizer = np.log(np.bincount(groups, weights=np.exp(scores)))
        nll = y @ (normalizer[groups] - scores)
        return nll + penalty * (beta @ beta) / 2, design.T @ gradient + penalty * beta

    result = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return z @ result.x[controls.shape[1] :], design


def predict(train, score, y, media, threads):
    sizes = score.campaign.map(train.campaign.value_counts()).fillna(0).to_numpy()
    local = frequencies(train, score, transfer=False)
    ranks = rank_scores(train, score, y, sizes, local, threads)
    controls, _ = matrices(train, score, local, linear=True)
    covers, topics, photos = media
    cover_shift, controls = media_adjustment(train, score, y, controls, covers, availability=True)
    topic_shift, _ = media_adjustment(train, score, y, controls, topics)
    photo_shift, _ = media_adjustment(train, score, y, controls, photos)
    weights = np.select([sizes > 1000, sizes >= 200], [1.0, 0.5], default=0.25)
    return (
        ranks
        + weights * cover_shift
        + np.where(sizes <= 1000, 0.25 * topic_shift, 0.0)
        + 0.25 * photo_shift
    )
