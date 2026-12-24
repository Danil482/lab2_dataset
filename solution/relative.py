"""Expected profile statistics from people in train, with out-of-fold predictions."""

import re

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder

from .contacts import ROLES

GROUPS = {
    "activity": ["posts", "pace", "writing"],
    "growth": ["seniority", "rise", "mobility"],
    "completeness": ["sections", "detail", "skill_count"],
    "recognition": ["endorsed", "depth", "breadth"],
}


def standardize(frame, train, floor):
    """Missing profile fields give zero deviation. Fit all moments within the fold."""
    sample = frame.iloc[train]
    mean = sample.mean()
    sd = sample.std(ddof=0).clip(lower=floor)
    return ((frame - mean) / sd).clip(-2.5, 2.5).fillna(0.0).to_numpy(dtype=float)


def peer_inputs(profiles, docs):
    """Only profile attributes. Exclude audience derivatives and all lead fields."""
    p, cat = profiles
    columns = [
        "career_span",
        "current_tenure",
        "jobs",
        "staff",
        "skills",
        "positions",
        "dated_positions",
        "dated_open_role",
        "education",
        "languages",
        "recent_starts",
        "headline",
        "summary",
        "open_role_description",
        "all_descriptions",
    ]
    x = p[columns].copy()
    for name, pattern in ROLES.items():
        x[name] = docs.now.str.contains(pattern, flags=re.I).astype(float)
    x["country"] = cat.country.fillna("").astype(str)
    x["industry"] = cat.industry.fillna("").astype(str)
    return x


def popularity(people, profiles, peer, train):
    """Predict follower log-count once per person, out of fold even inside train."""
    p = profiles[0]
    known = p.profile.eq(1) & p.missing_count.eq(0) & p.audience.notna()
    tr_people = set(people.iloc[train])
    valid_ix = np.flatnonzero(known)
    ids = people.iloc[valid_ix]
    unique = ids.drop_duplicates().sort_values()
    in_training = unique.isin(tr_people).to_numpy()
    idx = unique.index.to_numpy()
    tr, other = idx[in_training], idx[~in_training]
    prediction = pd.Series(np.nan, index=unique.to_numpy(), dtype=float)
    if len(tr) < 8:
        return pd.DataFrame(np.nan, index=p.index, columns=["expected", "residual"])

    def fit(a, b):
        if not len(b):
            return
        if set(people.iloc[a]) & set(people.iloc[b]):
            raise ValueError("Popularity is not out of fold")
        y = p.audience.iloc[a].to_numpy()
        if np.ptp(y) < 1.0e-12 or not (peer.iloc[a].nunique(dropna=False) > 1).any():
            pred = np.full(len(b), y.mean())
        else:
            reg = CatBoostRegressor(
                iterations=80,
                depth=4,
                learning_rate=0.07,
                l2_leaf_reg=8.0,
                loss_function="RMSE",
                random_seed=42,
                thread_count=3,
                verbose=False,
                allow_writing_files=False,
            )
            reg.fit(peer.iloc[a], y, cat_features=["industry", "country"])
            pred = reg.predict(peer.iloc[b])
        prediction.loc[people.iloc[b].to_numpy()] = pred

    for a, b in KFold(4, shuffle=True, random_state=2026).split(tr):
        fit(tr[a], tr[b])
    fit(tr, other)
    expected = people.map(prediction).where(known)
    residual = p.audience - expected
    return pd.DataFrame(dict(expected=expected, residual=residual))


def peers(people, profiles, peer, values, train):
    """Nested cross-fitting by distinct training person, never using outreach outcomes."""
    p, cat = profiles
    # Keep industry and profession; omit title levels, counters and the targets themselves.
    x = peer[["career_span", "staff", *ROLES.keys()]].copy()
    x["audience"] = p.audience.where(p.missing_count == 0)
    x["country"] = cat.country
    x["industry"] = cat.industry
    known = people[p.profile.eq(1)].drop_duplicates().sort_values()
    use = known.isin(set(people.iloc[train])).to_numpy()
    idx = known.index.to_numpy()
    tr, new = idx[use], idx[~use]
    pred = pd.DataFrame(np.nan, index=known.to_numpy(), columns=values.columns)
    if len(tr) < 8:
        return pred.reindex(people).reset_index(drop=True)

    def estimate(a, b):
        if not len(b):
            return
        if set(people.iloc[a]) & set(people.iloc[b]):
            raise ValueError("Peer prediction must exclude the recipient")
        target = values.iloc[a]
        mu = target.mean()
        sd = target.std(ddof=0)
        cols = sd.index[(sd > 1e-6) & (target.count() >= 5)]
        output = np.tile(mu.to_numpy(), (len(b), 1))
        if len(cols):
            cats = ["country", "industry"]
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=50)
            ohe.fit(x[cats].iloc[a])

            def design(ix):
                return np.column_stack(
                    [
                        x.drop(columns=cats).iloc[ix].to_numpy(dtype=float),
                        ohe.transform(x[cats].iloc[ix]),
                    ]
                )

            xa = design(a)
            if (np.ptp(np.nan_to_num(xa), axis=0) > 0).any():
                y = ((target[cols] - mu[cols]) / sd[cols]).clip(-4, 4)
                good = y.notna().any(axis=1).to_numpy()
                reg = CatBoostRegressor(
                    loss_function="MultiRMSEWithMissingValues",
                    depth=4,
                    iterations=55,
                    learning_rate=0.085,
                    l2_leaf_reg=10.0,
                    random_seed=2026,
                    thread_count=3,
                    verbose=False,
                    allow_const_label=True,
                    allow_writing_files=False,
                )
                reg.fit(xa[good], y.to_numpy()[good])
                z = reg.predict(design(b)).reshape(len(b), len(cols))
                output[:, values.columns.get_indexer(cols)] = (
                    z * sd[cols].to_numpy() + mu[cols].to_numpy()
                )
        pred.loc[people.iloc[b].to_numpy()] = output

    for a, b in KFold(4, shuffle=True, random_state=2026).split(tr):
        estimate(tr[a], tr[b])
    estimate(tr, new)
    result = pred.reindex(people).reset_index(drop=True)
    return (values - result).where(values.notna())


def relative_block(data, peer_pred, train):
    scaled = standardize(peer_pred, train, 0.4)
    predicted, residual = scaled.T
    active = data.numeric.present.to_numpy()
    li = (data.numeric.invite + data.numeric.direct).to_numpy()
    return np.column_stack(
        [
            0.40 * predicted,
            0.75 * residual,
            0.40 * np.abs(residual),
            0.28 * residual * predicted,
            0.28 * residual * active,
            0.28 * residual * li,
        ]
    )


def relative_features(data, profiles, docs, measures, train):
    people = data.keys.person
    peer = peer_inputs(profiles, docs)
    estimate = popularity(people, profiles, peer, train)
    z = relative_block(data, estimate, train)
    measures = measures.reindex(columns=sum(GROUPS.values(), []))
    differences = peers(people, profiles, peer, measures, train)
    blocks = [z]
    for fields in GROUPS.values():
        residual = standardize(differences[fields], train, 0.12)
        # Keep direction, size, and interaction with relative popularity.
        blocks.extend([0.30 * residual, 0.15 * np.abs(residual), 0.15 * residual * z[:, 1:2]])
    return np.column_stack(blocks)
