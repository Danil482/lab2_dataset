"""Retrospective features from unlabeled campaign memberships.
May depend on assignments made later. Keep separate from first-contact models.
"""

import numpy as np
import pandas as pd
from scipy import sparse

from . import additive


def design(t, fit, query):
    if (
        "label" in query
        or fit.person.isin(query.person).any()
        or fit.empty
        or not t.index.is_unique
        or not fit.index.intersection(query.index).empty
        or any(
            not part.index.is_unique
            or part[["campaign", "person"]].isna().any().any()
            or part.duplicated(["campaign", "person"]).any()
            for part in (fit, query)
        )
    ):
        raise ValueError("Non-disjoint split or query outcomes")
    keys = pd.Index(fit.campaign.unique())
    rows = pd.concat([fit[["person", "campaign"]], query[["person", "campaign"]]])
    people = pd.Index(rows.person.unique())
    p = people.get_indexer(rows.person)
    c = keys.get_indexer(rows.campaign)
    known = c >= 0
    m = np.zeros((len(people), len(keys)), float)
    m[p[known], c[known]] = 1.0
    n = fit.person.nunique()
    affinity = m[:n].T @ m[:n]
    size = affinity.diagonal()
    prob = affinity / size[:, None]
    cosine = affinity / np.sqrt(size[:, None] * size[None, :])
    a = np.where(known[:, None], prob[c], 0.0)
    sim = np.where(known[:, None], cosine[c], 0.0)
    present = m[p].copy()
    present[known, c[known]] = 0
    a[known, c[known]] = 0
    sim[known, c[known]] = 0
    missing = a * (1 - present)
    count = np.bincount(p)[p] - 1
    common = present * a
    count_pairs = pd.Series(list(map(tuple, m.astype(np.int8))))
    freq = count_pairs.map(count_pairs.iloc[:n].value_counts()).fillna(0.0).to_numpy()
    rep = (
        t.loc[
            rows.index,
            additive.CHANNELS
            + [
                "base_has_title",
                "base_has_country",
                "base_has_industry",
                "base_email_none",
                "base_email_free",
                "base_email_corporate",
            ],
        ]
        .fillna(0)
        .to_numpy(float)
    )
    others = np.zeros((len(people), rep.shape[1]))
    np.add.at(others, p, rep)
    extra = others[p] - rep
    counts = np.column_stack(
        [
            np.log1p(count),
            np.log1p(extra),
            extra / (1 + count[:, None]),
            count == 0,
            count > 3,
            count > 10,
        ]
    )
    affinity = np.column_stack(
        [
            np.log1p(freq[p]) / 2,
            np.log1p(missing.sum(1)),
            missing.max(1),
            common.max(1),
            (sim * present).max(1),
            np.log1p((sim * present).sum(1)),
            np.log1p((present - common).sum(1)),
            (missing > 0.6).sum(1).clip(0, 4),
            (missing > 0.9).sum(1).clip(0, 4),
            missing.max(1) > 0.75,
            np.log1p((sim * (1 - present)).sum(1)),
        ]
    )
    subject = np.column_stack([present, missing])
    indices = np.maximum(c, 0)
    coo = sparse.csr_matrix(
        (known.astype(float), (np.arange(len(rows)), indices)), shape=(len(rows), len(keys))
    )
    interaction = sparse.hstack(
        [coo.multiply(v[:, None]) for v in (count == 0, np.log1p(count), missing.max(1))],
        format="csr",
    )
    return {
        "density": counts,
        "deviation": affinity,
        "members": subject,
        "interactions": interaction,
    }
