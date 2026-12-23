"""Career and audience context for ranking a fixed, offline campaign release"""

from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np
import pandas as pd

from kairos_outreach.audience import Audience

MANAGEMENT = re.compile(r"\b(?:director|president|vice|head|manager|chief|lead)\b", re.I)


class Role(NamedTuple):
    company: str
    start: int
    end: int
    management: bool


def month_number(date: dict | None, missing: int) -> int:
    if not date or not date.get("year"):
        return missing
    return 12 * date["year"] + (date.get("month") or 1)


def career_fields(profile: dict, jobs: list[dict]) -> dict:
    roles = tuple(
        Role(job["companyName"], month_number(job.get("start"), 0),
             month_number(job.get("end"), 99999), bool(MANAGEMENT.search(job.get("title") or "")))
        for job in jobs if job.get("companyName")
    )
    return {"roles": roles, "has_link": "⟨URL⟩" in str(profile)}


def peer_flags(rows, train, company):
    """Count each training colleague once and exclude the recipient themselves"""
    valid = train & company.notna().to_numpy()
    peers = rows.loc[valid, ["person", "campaign"]].assign(company=company[valid])
    people = peers.groupby("company").person.nunique()
    campaigns = peers.groupby(["campaign", "company"]).size()
    keys = pd.MultiIndex.from_arrays([rows.campaign, company])
    return (company.map(people).fillna(0).to_numpy() > train,
            campaigns.reindex(keys, fill_value=0).to_numpy() > train)


def career_context(rows: pd.DataFrame, train: np.ndarray) -> np.ndarray:
    # Feeds end before first outreach
    # Anchor recency to the upper tail of training
    # post dates in each audience, using the earliest reference per recipient
    fit = rows.loc[train]
    dates = fit.groupby("campaign").latest.quantile(.995)
    anchor = rows.campaign.map(dates).groupby(rows.person).min().fillna(fit.latest.max())
    months = pd.to_datetime(anchor, unit="D")
    months = months.dt.year * 12 + months.dt.month
    careers = {}
    profiles = rows[rows.has_profile.eq(1)].drop_duplicates("person")
    for person, roles in zip(profiles.person, profiles.roles):
        month = months[person]
        active = next((role for role in roles if role.start <= month <= role.end), None)
        first = min((role.start for role in roles if role.start), default=month)
        careers[person] = {
            "prior": active.company if active else None,
            "current": roles[0].company if roles else None,
            "manager": int(active is not None and active.management),
            "employers": np.log1p(len({role.company for role in roles})),
            "parallel": int(sum(role.end == 99999 for role in roles) > 1),
            "transition": int(any(month - 12 <= role.end < month + 12 for role in roles)),
            "experience": max(0, month - first) / 240,
        }
    people = pd.DataFrame.from_dict(careers, orient="index")
    jobs = people.reindex(rows.person).set_axis(rows.index)
    cutoff = rows.person.map(anchor) - 30
    return np.nan_to_num(np.column_stack([
        *peer_flags(rows, train, jobs.prior), *peer_flags(rows, train, jobs.current),
        jobs.manager, jobs.employers, rows.latest.ge(cutoff), rows.latest_own.ge(cutoff),
        rows.has_link.eq(True), jobs.parallel, jobs.transition, jobs.experience,
    ]).astype(float))


def audience_rarity(rows: pd.DataFrame, train: np.ndarray, audience: Audience, other: np.ndarray) -> np.ndarray:
    """Compare each person's combination of list entries only to training people"""
    membership = audience.membership
    person = membership.index.get_indexer(rows.person)
    campaign = audience.campaign
    training_people = membership.index.isin(rows.person[train])
    fields = (4 * rows.has_title + 2 * rows.has_industry + rows.has_country).to_numpy()
    channel = (2 * rows.message + rows.invite).to_numpy()
    signatures = np.zeros(membership.shape, dtype=np.int32)
    columns = []
    # Zero encodes absence
    # Each richer signature retains the fields of the previous one
    step_count = int(rows.first_step.max()) + 1
    detailed = (fields * 3 + channel) * step_count + rows.first_step.to_numpy()
    for values in (np.zeros(len(rows), dtype=int), fields, detailed):
        signatures[person, campaign] = 1 + values
        _, pattern = np.unique(signatures, axis=0, return_inverse=True)
        counts = np.bincount(pattern[training_people], minlength=pattern.max() + 1)
        frequency = counts[pattern[person]] - train
        columns.extend([frequency == 0, np.log1p(frequency) / 3])

    # The rarest co-membership globally and among leads with the same fields filled
    group = campaign * 8 + fields
    conditional = np.zeros((membership.shape[1] * 8, membership.shape[1]))
    np.add.at(conditional, group[train], other[train])

    def least_common(counts):
        return np.where(other, counts - train[:, None], np.inf).min(axis=1)

    global_min = least_common(audience.overlap[campaign])
    field_min = least_common(conditional[group])
    columns.extend([global_min < 3, field_min < 3, global_min < 10, field_min < 10])
    return np.column_stack(columns)
