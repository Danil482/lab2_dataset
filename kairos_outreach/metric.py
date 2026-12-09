"""The AUC inside a campaign.

Take every two pairs of one campaign where one person replied and the other did not. The
metric is the share of those twos where the replier has the higher score (a tie counts one
half), pooled over all campaigns. A campaign without a reply, or where everyone replied,
has no such two and does not count. Anything that is the same for a whole campaign (its
texts, its sender, its timing) cannot raise this number: only what tells people of one
campaign apart can.

The interval resamples campaigns, because the pairs of one campaign are not independent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def campaign_counts(label, score, campaign) -> pd.DataFrame:
    """Per campaign: the concordant mass and the number of (replier, non-replier) twos."""
    d = pd.DataFrame({"y": np.asarray(label, int), "s": np.asarray(score, float),
                      "c": np.asarray(campaign)})
    d["r"] = d.groupby("c")["s"].rank(method="average")
    d["ry"] = d["r"] * d["y"]
    g = d.groupby("c").agg(n=("y", "size"), pos=("y", "sum"), ry=("ry", "sum"))
    g["twos"] = g["pos"] * (g["n"] - g["pos"])
    g["concordant"] = g["ry"] - g["pos"] * (g["pos"] + 1) / 2.0
    return g[g["twos"] > 0]


def within_campaign_auc(label, score, campaign) -> float:
    g = campaign_counts(label, score, campaign)
    return float(g["concordant"].sum() / g["twos"].sum()) if len(g) else float("nan")


def within_campaign_auc_ci(label, score, campaign, n_boot: int = 1000,
                           seed: int = 42) -> tuple[float, float, float, int]:
    """The AUC, a 95 % interval from resampling campaigns, and the campaigns that count."""
    g = campaign_counts(label, score, campaign)
    if not len(g):
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    conc, twos = g["concordant"].to_numpy(), g["twos"].to_numpy()
    draws = rng.integers(0, len(g), size=(n_boot, len(g)))
    boot = conc[draws].sum(axis=1) / twos[draws].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(conc.sum() / twos.sum()), float(lo), float(hi), int(len(g))
