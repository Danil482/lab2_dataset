"""Fit the distribution of replies over recipients within each campaign"""

import numpy as np
from scipy.optimize import minimize


def listwise_fit(matrix, labels, campaigns, penalty=50.0, size_power=.1):
    """Regularized softmax cross-entropy, with uniform target mass over repliers"""
    _, group = np.unique(campaigns, return_inverse=True)
    positives = np.bincount(group, weights=labels)
    negatives = np.bincount(group) - positives
    weights = negatives ** size_power
    # Keep regularization comparable across folds
    # Zero-reply campaigns have no gradient
    weights *= labels.sum() / (weights @ positives)
    target = labels * weights[group]
    mass = weights * positives
    transpose = matrix.T.tocsr()

    def objective(beta):
        score = matrix @ beta
        # A per-campaign offset cancels out in the softmax
        maximum = np.full(len(mass), -np.inf)
        np.maximum.at(maximum, group, score)
        score -= maximum[group]
        exp_score = np.exp(score)
        denominator = np.bincount(group, weights=exp_score)
        loss = mass @ np.log(denominator) - target @ score + .5 * penalty * (beta @ beta)
        derivative = exp_score * (mass / denominator)[group] - target
        return loss, transpose @ derivative + penalty * beta

    result = minimize(objective, np.zeros(matrix.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 150, "ftol": 2e-8})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x
