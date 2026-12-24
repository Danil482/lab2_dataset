"""Rebuild R4 and R4 + G2 after encoding the two profile sets with encode_profiles.py."""

import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from sklearn.model_selection import StratifiedGroupKFold

from kairos_outreach import features
from kairos_outreach.data import DATA_DIR
from r4 import (OUT, VECTORS, blend, cohort_parts, cohort_scores, correction,
                endorsements, groups, role_flags, semantic_scores, vector_rows)

KEYS = ["pair", "person", "campaign", "split", "label"]
DEST = Path("results/g2")
SEED = 2411


def inputs():
    # Keep only train responses, before calling any feature or model code.
    rows = []
    with (DATA_DIR / "pairs.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            row["label"] = int(row["label"]) if row["split"] == "train" else np.nan
            row["first_step"] = int(row["first_step"])
            rows.append(row)
    data = pd.DataFrame(rows)
    if (set(data.split) != {"train", "val", "test"} or not data.pair.is_unique
            or data.duplicated(["person", "campaign"]).any()
            or data.groupby("person").split.nunique().max() != 1):
        raise ValueError("Check pair identifiers and person splits")
    # build() otherwise reloads the full pairs.csv. Supply the masked table instead.
    with patch.object(features, "load_pairs", return_value=data):
        base = features.build().drop(columns=KEYS)
    return data, pd.concat([base, role_flags(data.lead_title, "role")], axis=1)


def r4_offsets(train, x):
    """Out-of-fold R4 logits for fitting G2, grouping all rows of a person."""
    g = groups(train)
    professional = endorsements(train)
    vectors = [vector_rows(OUT / (VECTORS[k] + ".npz"), train.person)
               for k in ("text", "skills")]
    offsets = np.full(len(train), np.nan)
    cv = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
    for fit, hold in cv.split(train, train.label, train.person):
        if set(train.person.iloc[fit]) & set(train.person.iloc[hold]):
            raise ValueError("Overlapping people in folds")
        parts = [logit(blend(x, train, fit, hold))]
        for v, valid in vectors:
            parts.append(0.25 * correction(v, valid, train.label.to_numpy(), fit, hold, 4.0))
        parts.extend(cohort_parts(train, g, professional, fit, hold))
        offsets[hold] = np.column_stack(parts).sum(axis=1)
    if not np.isfinite(offsets).all():
        raise ValueError("Incomplete R4 offsets")
    return offsets


def graph(data, campaigns):
    """Assume the person's entire set of campaign memberships is known."""
    m = len(campaigns)
    c = campaigns.get_indexer(data.campaign)
    if (c < 0).any():
        raise ValueError("A campaign was absent from train")
    p, people = pd.factorize(data.person)
    edges = np.zeros((len(people), m), dtype=np.int32)
    edges[p, c] = 1
    other = edges[p]
    other[np.arange(len(c)), c] = 0
    i, j = np.nonzero(other)
    joint = sparse.csr_matrix((np.ones(len(i)), (i, c[i] * m + j)), shape=(len(c), m * m))
    degree = sparse.csr_matrix(np.log1p(other.sum(axis=1))[:, None])
    return sparse.hstack([degree, other, joint], format="csr")


def fit_graph(train, offset):
    c, campaigns = pd.factorize(train.campaign)
    current = sparse.eye(len(campaigns), format="csr")[c]
    z = sparse.hstack([current, graph(train, campaigns)], format="csr")
    labels = train.label.to_numpy()

    def objective(w):
        logits = offset + z @ w
        loss = np.logaddexp(0., logits).sum() - labels @ logits + 0.5 * (w @ w)
        return loss, z.T @ (expit(logits) - labels) + w

    result = minimize(objective, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 600, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    # Campaign intercepts are constant within each ranking and used only during fitting.
    return campaigns, result.x[len(campaigns):]


def main():
    data, x = inputs()
    mask = data.split.eq("train")
    train = data.loc[mask].reset_index(drop=True)
    train["label"] = train.label.astype(int)
    offsets = r4_offsets(train, x.loc[mask].reset_index(drop=True))
    campaigns, weights = fit_graph(train, offsets)
    DEST.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        rows = mask | data.split.eq(split)
        frame = data.loc[rows].reset_index(drop=True)
        fit = np.flatnonzero(frame.split.eq("train"))
        hold = np.flatnonzero(frame.split.eq(split))
        with threadpool_limits(2):
            base = blend(x.loc[rows].reset_index(drop=True), frame, fit, hold)
            semantic = semantic_scores(frame, fit, hold, base, split)
            r4 = cohort_scores(frame, fit, hold, semantic)
        query = frame.iloc[hold]
        adjustment = graph(query, campaigns) @ weights
        g2 = np.where(adjustment == 0, r4, expit(logit(r4) + adjustment))
        for name, scores in (("R4", r4), ("G2", g2)):
            if not np.isfinite(scores).all():
                raise ValueError(f"Invalid {name} scores on {split}")
            path = DEST / f"{name}_{split}.csv"
            query[["pair"]].assign(score=scores).to_csv(path, index=False)
            print(f"Saved {len(query)} scores to {path}")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
