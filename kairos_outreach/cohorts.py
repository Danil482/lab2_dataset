"""Small-sample response corrections for the offline consensus ranking"""

import numpy as np
import pandas as pd

from kairos_outreach.audience import Audience


def _excess(labels, expected, train, *keys, zero_only=False):
    """Compare observed and expected reply counts on the square-root scale"""
    counts = pd.DataFrame({"observed": labels, "expected": expected})
    totals = counts.groupby(list(keys)).transform("sum").loc[~train]
    # The dead zone suppresses weak effects and gives unseen groups a zero offset
    diff = 2 * (np.sqrt(totals.observed + .5) - np.sqrt(totals.expected + .5))
    excess = np.sign(diff) * (diff.abs() - 2).clip(lower=0)
    return excess.where(totals.observed.eq(0), 0) if zero_only else excess


def cohort_adjustment(rows: pd.DataFrame, train: np.ndarray, *, audience=None) -> pd.Series:
    """Estimate offsets for held-out people using response counts from training only"""
    if audience is None:
        audience = Audience.from_rows(rows, train)
    group = pd.Series(audience.group, index=rows.index)
    related = rows.groupby([group, rows.person])
    repeated = related.person.transform("size").gt(1)
    title_seen = related.has_title.transform("max")
    other_message = rows.groupby("person").message.transform("sum").gt(rows.message)

    labels = rows.label.where(train)
    expected = labels.groupby(rows.campaign).transform("mean").where(train)
    listing = (group, repeated, rows.has_title, title_seen)
    shared = _excess(labels, expected, train, *listing)
    detailed = _excess(labels, expected, train, *listing, rows.has_industry,
                       other_message, rows.has_profile, zero_only=True)
    # Only use a more specific audience when its parent is inconclusive
    adjustment = shared.where(shared.ne(0), detailed)
    channel = _excess(labels, expected, train, rows.campaign, repeated,
                      rows.has_industry, rows.lead_email, zero_only=True)
    return (.30 * (adjustment + channel)).clip(-.75, .75)


def reachability_adjustment(rows: pd.DataFrame, train: np.ndarray, audience: Audience) -> pd.Series:
    """Discount underperforming contact patterns relative to comparable training leads"""
    group = pd.Series(audience.group, index=rows.index)
    related = rows.groupby([group, rows.person])
    repeated = related.person.transform("size").gt(1)
    title_seen = related.has_title.transform("max")
    contacts = rows.groupby("person")
    other_message = contacts.message.transform("sum").gt(rows.message)
    other_invite = contacts.invite.transform("sum").gt(rows.invite)

    labels = rows.label.where(train)
    matched = [rows.campaign, rows.first_channel, rows.has_profile]
    expected = labels.groupby(matched).transform("mean").where(train)
    patterns = [
        (repeated, rows.plan_kind, rows.has_industry, other_invite),
        (repeated, title_seen, rows.campaign, other_message),
        (group, other_message, rows.has_title, rows.has_industry, rows.has_country),
    ]
    # These groups overlap, so use the strongest deficit only once
    effects = [_excess(labels, expected, train, *keys) for keys in patterns]
    return (.20 * pd.concat(effects, axis=1).min(axis=1)).clip(-.5, 0)
