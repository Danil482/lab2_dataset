"""Profile text and occupational context, with capped reply contributions in training."""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from sklearn.preprocessing import OneHotEncoder

from kairos_outreach.data import load_profile

from . import activity, additive, documents, features

TOPICS = {
    "discussion": "question thoughts comment comments share discuss join agree opinion feedback",
    "contact": "network follow connect message dm chat contact reach talk inbox",
    "questions": "how what when who why which where can",
    "appreciation": "thanks thank happy grateful proud delighted excited great congratulations",
    "recruiting": "hiring job apply opportunity role recruiting recruit vacancy career",
    "events": "event register meet webinar conference session summit panel today week",
    "commercial": "business sale sales growth customer customers client clients market launch "
    "funding investment partnership strategy",
}
WORDS = {k: frozenset(words.split()) for k, words in TOPICS.items()}
STRIP = re.compile(r"⟨[^⟩]*⟩|\b[A-Z_]+_\d+\b|https?://\S+")
PREFIX = 1600
SOURCE_COLS = [f"level_{key}" for key in features.LEVELS] + additive.CHANNELS
JOB_FIELDS = {"employer_industry": 40, "employment_type": 20}


def fields(profile):
    """No company names, persistent codes or private contact details."""
    text = documents._profile(profile).replace("\n", " ")[:PREFIX]
    words = set(features.WORD.findall(STRIP.sub(" ", text).lower()))
    positions = profile.get("fullPositions") or profile.get("position") or []
    if isinstance(positions, dict):
        positions = [positions]
    job = positions[0] if positions and isinstance(positions[0], dict) else {}
    row = {key: int(not group.isdisjoint(words)) for key, group in WORDS.items()}
    row["employer_industry"] = features._clean(str(job.get("companyIndustry") or ""))
    row["employment_type"] = features._clean(str(job.get("employmentType") or ""))
    return row


def add_fields(data, table):
    pairs = pd.read_csv(data / "pairs.csv", usecols=["pair", "person"]).set_index(
        "pair", verify_integrity=True
    )
    ids = pairs.loc[table.index, "person"]
    profiles = {
        person: fields(load_profile(person, data))
        for person in ids[table.base_has_profile.eq(1)].unique()
    }
    extra = pd.DataFrame.from_dict(profiles, orient="index", columns=[*TOPICS, *JOB_FIELDS])
    extra = extra.reindex(ids).set_axis(table.index)
    extra[list(JOB_FIELDS)] = extra[list(JOB_FIELDS)].fillna("")
    extra[list(TOPICS)] = extra[list(TOPICS)].fillna(0).astype(float)
    return table.join(extra, validate="1:1")


@dataclass
class Transform:
    state: activity.State
    encoders: dict


def design(frame, campaign, state=None):
    base, fitted = activity.design(frame, campaign, None if state is None else state.state)
    if state is None:
        encoders = {
            key: OneHotEncoder(min_frequency=freq, handle_unknown="ignore").fit(frame[[key]])
            for key, freq in JOB_FIELDS.items()
        }
        state = Transform(fitted, encoders)

    out = [base]
    out.extend(encoder.transform(frame[[key]]) for key, encoder in state.encoders.items())
    out.append(frame[list(TOPICS)].to_numpy(float))
    src = frame[["other_source"]].to_numpy(float)
    out.append(1.5 * src * frame[SOURCE_COLS].fillna(0).to_numpy(float))
    return sparse.hstack(out, format="csr"), state


def _objective(w, x, y, groups, replies, weight, ridge):
    scores = x @ w
    maxima = np.full(len(replies), -np.inf)
    np.maximum.at(maxima, groups, scores)
    shifted = scores - maxima[groups]
    exp = np.exp(shifted)
    denom = np.bincount(groups, weights=exp)
    if weight is not None:
        y = y * weight[groups]
        replies = replies * weight
    loss = replies @ np.log(denom) - y @ shifted
    residual = exp * (replies / denom)[groups] - y
    n = replies.sum()
    return loss / n + ridge * (w @ w) / 2, x.T @ residual / n + ridge * w


def targets(y, person, cap=2.0):
    """A person with k replies gets weight min(1, cap / k) on each positive."""
    codes = pd.factorize(np.asarray(person))[0]
    y = np.asarray(y, dtype=float)
    if y.shape != codes.shape or (codes < 0).any() or not np.isin(y, [0, 1]).all() or cap <= 0:
        raise ValueError("Invalid training rows or cap")
    total = np.bincount(codes, weights=y)
    return y * np.minimum(1.0, cap / np.maximum(1.0, total[codes]))


def fit_weights(matrix, train, power=0.5, cap=2.0):
    """Use binary labels to count negatives, then apply the cap to reply mass only."""
    group = pd.factorize(train.campaign)[0]
    if matrix.shape[0] != len(train) or (group < 0).any():
        raise ValueError("Missing or misaligned campaign")
    y = targets(train.label, train.person, cap)
    negatives = np.bincount(group) - np.bincount(group, weights=train.label)
    weights = np.where(negatives > 0, negatives**power, 0)
    replies = np.bincount(group, weights=y)
    init = np.zeros(matrix.shape[1])
    if not (weights @ replies):
        return init
    result = minimize(
        _objective,
        init,
        method="L-BFGS-B",
        jac=True,
        args=(matrix, y, group, replies, weights, additive.RIDGE),
        options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def large_campaigns(campaigns, state):
    counts = state.state.shared.sizes
    return pd.Series(np.asarray(campaigns)).map(counts).fillna(0).gt(900).to_numpy()


def pooled(train_matrix, query_matrix, fit, query, state):
    """Average a shared model and a specialist for the campaign's size class."""
    large = large_campaigns(fit.campaign, state)
    shared = fit_weights(train_matrix, fit)
    small_w, large_w = [
        fit_weights(train_matrix[g], fit.loc[g]) if g.any() else shared for g in (~large, large)
    ]

    def scores(x, rows):
        is_large = large_campaigns(rows.campaign, state)
        local = np.where(is_large, x @ large_w, x @ small_w)
        return pd.Series((x @ shared + local) / 2, index=rows.index)

    return scores(train_matrix, fit), scores(query_matrix, query)
