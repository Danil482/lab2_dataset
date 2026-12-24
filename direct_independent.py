"""Rank recipients within each campaign using direct_independent."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from kairos_outreach.data import DATA_DIR
from signals import inputs

OUT = Path(__file__).parent / 'results/predictions/direct_independent.csv'


def choice(x, y, group, penalty=30):
    """One softmax choice per reply, with the campaign as its choice set."""
    group = np.unique(group, return_inverse=True)[1].ravel()
    counts = np.bincount(group, weights=y)

    def loss(w):
        s = x @ w
        peak = np.full(len(counts), -np.inf)
        np.maximum.at(peak, group, s)
        s -= peak[group]
        e = np.exp(s)
        z = np.bincount(group, weights=e)
        error = counts[group] * e / z[group] - y
        value = counts @ np.log(z) - y @ s + penalty * (w @ w) / 2
        return value, x.T @ error + penalty * w

    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def independent(other, y, group, train):
    """Estimate separate smoothed log likelihood ratios for each other roster."""
    score = np.zeros(len(other))
    for c in np.unique(group):
        idx = group == c
        local = y[group[train] == c]
        seen = other[idx & train]
        pos = seen.T @ local
        neg = seen.sum(0) - pos
        # Shrink reply-side membership frequencies towards non-repliers.
        p0 = (neg + 0.5) / (len(local) - local.sum() + 1)
        p1 = (pos + 5 * p0) / (local.sum() + 5)
        coef = np.log(p1 / p0) - np.log((1 - p1) / (1 - p0))
        score[idx] = other[idx] @ np.clip(coef, -2, 2)
    return score


def graph_choice_matrix(z, other, group):
    """Shared membership effects plus a separate deviation for each ordered pair."""
    rows, cols = np.nonzero(other)
    n, k = other.shape
    interactions = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, group[rows] * k + cols)), shape=(n, k * k))
    # With choice penalty 30 this yields penalty 5 for binary membership effects.
    return sparse.hstack([z, other * np.sqrt(6), interactions * np.sqrt(6)], format='csr')


@threadpool_limits.wrap(limits=1, user_api='blas')
def direct(x, other, group, train, y):
    """Fit on explicitly supplied training labels. No evaluation labels are passed."""
    memberships = pd.DataFrame(other, index=x.index,
                               columns=[f'member_{j}' for j in range(other.shape[1])])
    tree_x = pd.concat([x, memberships], axis=1)
    tree = LGBMClassifier(n_estimators=220, learning_rate=0.035, num_leaves=12,
                          min_child_samples=60, reg_lambda=2, colsample_bytree=.8,
                          random_state=42, n_jobs=6, verbosity=-1)
    tree.fit(tree_x[train], y)
    tree_score = tree.predict(tree_x, raw_score=True)
    # Continuous inputs and missing flags. Centering within a choice set
    # removes campaign constants from the conditional log likelihood.
    z = x.fillna(x[train].median()).fillna(0)
    z = z.assign(**{k+'_missing': x[k].isna().astype(float) for k in x if x[k].isna().any()})
    z = z - z.groupby(group).transform('mean')
    z = StandardScaler().fit(z[train]).transform(z).clip(-5, 5)
    z = graph_choice_matrix(z, other, group)
    w = choice(z[train], y, group[train])
    rank = z @ w
    return .6 * tree_score + .4 * rank


def midrank(values, group):
    """Midpoint percentile, so a constant score contributes exactly 0.5."""
    grouped = pd.Series(values).groupby(group)
    return ((grouped.rank(method='average') - .5) / grouped.transform('size')).to_numpy()


def graph_blend(raw, correction, group):
    return .9 * midrank(raw, group) + .1 * midrank(correction, group)


def fit_score(pairs, x, other):
    train = pairs.split.eq('train').to_numpy()
    y = pairs.loc[train, 'label'].to_numpy(dtype=float)
    group = np.unique(pairs.campaign, return_inverse=True)[1].ravel()
    raw = direct(x, other, group, train, y)
    correction = independent(other, y, group, train)
    scores = np.empty(len(raw))
    for idx in pairs.groupby('split').indices.values():
        scores[idx] = graph_blend(raw[idx], correction[idx], group[idx])
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DATA_DIR)
    local = OUT.parents[1] / 'e5'
    default = str(local) if (local / 'model.safetensors').exists() else 'intfloat/multilingual-e5-small'
    parser.add_argument('--model', default=default, help='E5 model ID or local snapshot')
    args = parser.parse_args()
    pairs, x, other = inputs(args.data, args.model)
    pairs.loc[pairs.split != 'train', 'label'] = np.nan
    scores = fit_score(pairs, x, other)
    out = pairs.loc[pairs.split.isin(['val', 'test']), ['pair']].copy()
    out['score'] = scores[out.index]
    if not out.pair.is_unique or not np.isfinite(out.score).all():
        raise ValueError('Duplicate pairs or non-finite scores')
    OUT.parent.mkdir(exist_ok=True, parents=True)
    out.to_csv(OUT, index=False)
    print(f'Wrote {len(out):,} predictions to {OUT.name}')


if __name__ == '__main__':
    main()
