"""Linear ranking with a separate softmax for each campaign."""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator
from sklearn.preprocessing import OneHotEncoder


def categorical_blocks(d, train):
    c = d.categories.copy()
    c["activity"] = d.numeric.present.astype(int).astype(str)

    def codes(combos, scale):
        features = {}
        for combo in combos:
            key = combo[0]
            series = c[key]
            for f in combo[1:]:
                series = series + "|" + c[f]
                key += "_" + f
            features[key] = series
        x = pd.DataFrame(features)
        encoder = OneHotEncoder(handle_unknown="ignore").fit(x.iloc[train])
        return scale * encoder.transform(x)

    basic = codes([("country",), ("industry",), ("channel",), ("step",)], 0.9)
    shared = codes([("pattern",), ("path",)], 2.8)
    conditional = codes([("campaign", "pattern"), ("campaign", "path")], 2.6)
    special = codes([("path", "mail"), ("channel", "mail"), ("campaign", "path", "mail")], 1.5)
    active = codes([("path", "activity"), ("campaign", "path", "activity")], 1.5)
    return sparse.hstack([basic, shared, conditional, special], format="csr"), active


def base_features(data, profiles, train):
    """Fit imputers and vocabularies on the current training people only."""
    features, codes = profiles
    x = (data.numeric - data.numeric.iloc[train].mean()).clip(-3, 3)
    categories, activity = categorical_blocks(data, train)
    original = sparse.hstack([categories, activity, x], format="csr")
    f = features.fillna(features.iloc[train].median().fillna(0))
    z = (f - f.iloc[train].mean()).clip(-3, 3).to_numpy()
    c = data.categories
    extra = codes.copy()
    extra["path_profile"] = c.path + "/" + f.profile.astype(str)
    extra["campaign_profile"] = c.campaign + "/" + extra.path_profile
    ohe = OneHotEncoder(handle_unknown="ignore").fit(extra.iloc[train])
    full = sparse.hstack([original, z, 1.3 * ohe.transform(extra)], format="csr")
    return full


def extended(base, extra):
    """Sparse controls plus dense products without creating a dense category block."""
    width = base.shape[1]

    def mv(weights):
        w = weights.ravel()
        return base @ w[:width] + extra @ w[width:]

    def rmv(delta):
        s = delta.ravel()
        return np.r_[base.T @ s, extra.T @ s]

    return LinearOperator((len(extra), width + extra.shape[1]), matvec=mv, rmatvec=rmv, dtype=float)


def fit(x, y, campaigns):
    """Minimize the negative log probability of each reply, with L2 penalty."""
    unique, group = np.unique(campaigns, return_inverse=True)
    replies = np.bincount(group, weights=y)
    penalty = 32.0

    def objective(w):
        scores = x @ w
        high = np.full(len(unique), -np.inf)
        np.maximum.at(high, group, scores)
        exp_scores = np.exp(scores - high[group])
        sums = np.bincount(group, weights=exp_scores)
        loss = (np.log(sums) + high) @ replies - scores @ y
        grad = exp_scores * (replies / sums)[group] - y
        return loss + penalty / 2 * (w @ w), x.T @ grad + penalty * w

    result = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-9, "maxiter": 300},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x
