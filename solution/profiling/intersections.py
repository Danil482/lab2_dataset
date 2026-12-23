"""Intersections of outreach audiences in the fixed retrospective release."""

import numpy as np
import pandas as pd
from scipy import sparse

from . import list_graph


def blocks(t, fit, query):
    graph = list_graph.design(t, fit, query)
    keys = pd.Index(fit.campaign.unique())
    rows = pd.concat([fit[["person", "campaign"]], query[["person", "campaign"]]])
    campaign = keys.get_indexer(rows.campaign)
    known = campaign >= 0
    channels = t.loc[
        rows.index,
        ["base_first_email", "base_first_linkedin_message", "base_first_linkedin_invite"],
    ].to_numpy(float)
    people = pd.Index(rows.person.unique())
    who = people.get_indexer(rows.person)
    active = graph["members"][:, : len(keys)]
    incidence = np.zeros((len(people), len(keys)), float)
    incidence[who[known], campaign[known]] = 1.0
    m = incidence[: fit.person.nunique()]
    shared = m.T @ m
    similar = shared / np.sqrt(shared.diagonal()[:, None] * shared.diagonal()[None, :])
    np.fill_diagonal(similar, 0)
    sim = similar[np.maximum(0, campaign)] * known[:, None]
    different = active * (1.0 - sim)
    core = np.zeros_like(active)
    same = np.zeros_like(active)
    for k in range(channels.shape[1]):
        ch = np.zeros_like(incidence)
        ch[who[known], campaign[known]] = channels[known, k]
        affected = ch[who] * active
        same += affected * channels[:, k, None]
        core += affected * (1 if k == 0 else -1)
    pair_sparse = sparse.csr_matrix(
        (known.astype(float), (np.arange(len(rows)), np.maximum(0, campaign))),
        shape=(len(rows), len(keys)),
    )
    # Separate effects for each intersection with sufficient training support.
    cross = []
    for j in range(len(keys)):
        ok = shared[:, j] >= 12
        if ok.any():
            cross.append(pair_sparse[:, ok].multiply(active[:, j, None]))
    joint = sparse.hstack(cross, format="csr") if cross else sparse.csr_matrix((len(rows), 0))
    close = sim > 0.45
    count = (active * close).sum(1)
    size = close.sum(1)
    absent = (1 - active) * close
    same_count = (same * close).sum(1)
    other_count = active.sum(1) - same.sum(1)
    extra = np.column_stack(
        [
            np.log1p(size - count),
            np.log1p(count),
            count / np.maximum(size, 1),
            (count == 0) & (size > 0),
            (size == count) & (size > 0),
            size - count == 1,
            np.log1p((sim * absent).sum(1)),
            np.log1p(different.sum(1)),
            np.log1p(same_count),
            np.log1p(other_count),
            other_count > 0,
            (sim * same).max(1),
            (sim * (active - same)).max(1),
        ]
    )
    base = sparse.hstack([sparse.csr_matrix(item) for item in graph.values()], format="csr")
    return {
        "base": base,
        "joint": joint,
        "groups": sparse.csr_matrix(extra),
        "medium": sparse.csr_matrix(np.column_stack([same, core])),
    }
