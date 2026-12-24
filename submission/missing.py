"""Rank leads without profiles using a training-only discriminator."""

import numpy as np
import pandas as pd
from submission.train import masses


def rule(a, h, score):
    x = a[a.has_profile.eq(0)]
    keys = [
        "has_title",
        "has_industry",
        "has_country",
        "email_free",
        "email_corporate",
        "first_email",
        "first_linkedin_invite",
    ]
    # Within each training fold only, select the strongest binary discriminator.
    g = masses(x, x[keys]).sum()
    delta = g.drop("n") / g.n - 0.5
    k = delta.abs().idxmax()
    direction = np.sign(delta[k])
    result = score.copy()
    y = h[h.has_profile.eq(0)]
    for _, q in y.groupby("campaign"):
        order = direction * q[k]
        if order.nunique() < 2:
            continue
        order = order.sort_values(kind="stable")
        slots = pd.Series(np.sort(score.loc[order.index]), index=order.index)
        result.loc[order.index] = slots.groupby(order).transform("mean")
    return result, k, int(direction)
