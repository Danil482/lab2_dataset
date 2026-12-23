"""Regularized logistic ranking over all within-campaign comparisons"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def pairwise_fit(X, y, campaign, penalty, exponent, *, offset=None):
    """Fit every discordant training pair, with partial downweighting of large campaigns

    Compute gradients in row-score space before multiplying by the feature matrix
    This avoids allocating a sparse feature difference for every training pair
    """
    left, right, weights = [], [], []
    for c in np.unique(campaign):
        pos = np.flatnonzero((campaign == c) & (y == 1))
        neg = np.flatnonzero((campaign == c) & (y == 0))
        if pos.size and neg.size:
            left.append(np.repeat(pos, len(neg)))
            right.append(np.tile(neg, len(pos)))
            weights.append(np.full(len(pos) * len(neg), len(neg) ** -exponent))
    left, right, weights = (np.concatenate(arr) for arr in (left, right, weights))
    weights *= y.sum() / weights.sum()
    xt = X.T.tocsr()
    # Optional fixed margins let a second-stage model learn only the residual
    initial = 0. if offset is None else np.asarray(offset, dtype=float)

    def objective(beta):
        score = X @ beta + initial
        diff = score[right] - score[left]
        loss = np.sum(weights * np.logaddexp(0., diff)) + .5 * penalty * (beta @ beta)
        slope = weights * expit(diff)
        derivative = np.bincount(right, slope, minlength=X.shape[0]) - np.bincount(left, slope, minlength=X.shape[0])
        return loss, xt @ derivative + penalty * beta

    opt = minimize(objective, np.zeros(X.shape[1]), method="L-BFGS-B", jac=True,
                   options={"maxiter": 110, "ftol": 2e-8})
    if not opt.success and opt.status != 1:
        raise RuntimeError(opt.message)
    return opt.x
