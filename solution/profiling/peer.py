"""Label-free overlap of professional skills with a campaign's training recipients."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from kairos_outreach.data import load_profile

from .features import _clean


def names(profile):
    """Keep whole skill names. Endorsements and other metadata are excluded."""
    items = profile.get("skills") or []
    cleaned = (_clean(str(s.get("name") or "")) for s in items if isinstance(s, dict))
    return tuple(sorted({name for name in cleaned if name}))


def build(data, table, people=None):
    """Read each available profile once and return a Series indexed by pair."""
    data = Path(data)
    if people is None:
        people = (
            pd.read_csv(data / "pairs.csv", usecols=["pair", "person"])
            .set_index("pair", verify_integrity=True)
            .person
        )
    owners = people.reindex(table.index)
    if not table.index.is_unique or owners.isna().any():
        raise ValueError("Missing or duplicate pair")
    available = table.base_has_profile.eq(1)
    cache = {owner: names(load_profile(owner, data)) for owner in owners[available].unique()}
    return pd.Series(
        [cache[owner] if present else () for owner, present in zip(owners, available)],
        index=table.index,
        name="skill_names",
        dtype=object,
    )


def correction(fit, query, skills):
    """Add to raw pooled margins before ranking. No outcomes are required.

    Every training recipient counts once in their campaign, even if several
    skills match. Recipients with no reported skills still count in the denominator.
    """
    if (
        not fit.index.is_unique
        or not query.index.is_unique
        or not skills.index.is_unique
        or not fit.index.intersection(query.index).empty
        or fit.person.isin(query.person).any()
    ):
        raise ValueError("Expected distinct pairs and person-disjoint fit and query rows")
    train_names = skills.loc[fit.index].to_numpy()
    query_names = skills.loc[query.index].to_numpy()
    reference = fit.groupby("campaign", sort=False).indices
    result = np.zeros(len(query))
    for campaign, rows in query.groupby("campaign", sort=False).indices.items():
        idx = reference.get(campaign)
        if idx is None:
            continue
        by_name = defaultdict(set)
        for i in idx:
            for name in train_names[i]:
                by_name[name].add(i)
        for j in rows:
            matched = set()
            for name in query_names[j]:
                matched.update(by_name.get(name, ()))
            result[j] = len(matched) / len(idx)
    return pd.Series(0.2 * result, index=query.index)
