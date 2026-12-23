"""Pre-contact activity, occupational signals and first-contact interactions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from kairos_outreach.data import load_profile

from . import additive, features, response

BREAKS = (100, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 10000)
CAREER = [f"role_{k}" for k in features.ROLES] + [f"level_{k}" for k in features.LEVELS]
SKILLS = ["endorse_total", "endorse_max", "endorse_mean"]


def profile_fields(record):
    jobs = record.get("fullPositions") or record.get("position") or []
    if isinstance(jobs, dict):
        jobs = [jobs]
    current = next(
        (p for p in jobs if isinstance(p, dict) and features._month(p, "end") is None), {}
    )
    title = features._clean(current.get("title") or "")
    headline = features._clean(record.get("headline") or "")
    fields = {}
    for kind, patterns, text in (
        ("role", features.ROLES, title),
        ("level", features.LEVELS, headline),
    ):
        for key, pattern in patterns.items():
            fields[f"{kind}_{key}"] = int(bool(re.search(rf"\b(?:{pattern})\b", text)))
    counts = [
        int(s.get("endorsementsCount") or 0)
        for s in record.get("skills") or []
        if isinstance(s, dict)
    ]
    fields.update(
        zip(
            SKILLS,
            np.log1p([sum(counts), max(counts, default=0), sum(counts) / max(1, len(counts))]),
        )
    )
    return fields


def augment(data, table):
    """Read only the release. No author history from another dataset."""
    keys = pd.read_csv(data / "pairs.csv", usecols=["pair", "person"]).set_index(
        "pair", verify_integrity=True
    )
    people = pd.read_csv(data / "people.csv").set_index("person", verify_integrity=True)
    ids = keys.loc[table.index, "person"]
    extra = {}
    for person in ids.unique():
        if not people.at[person, "has_profile"]:
            continue
        row = profile_fields(load_profile(person, data))
        feed = json.loads((data / "posts" / f"{person}.json").read_text(encoding="utf-8"))
        if feed["author"] != person:
            raise ValueError("Mismatched feed")
        dates = [post.get("postedDateTimestamp") or 0 for post in feed["posts"]]
        last = max(dates, default=0)
        row["latest_day"] = last / 86_400_000 if last > 0 else np.nan
        extra[person] = row
    frame = pd.DataFrame.from_dict(extra, orient="index", columns=CAREER + SKILLS + ["latest_day"])
    frame = frame.reindex(ids).set_axis(table.index)
    frame["other_source"] = table.base_has_profile - ids.map(people.in_kairos)
    return table.join(frame, validate="1:1")


def reference_days(frame, campaigns):
    """The high quantile is a cohort reference date. Send dates are unavailable."""
    return frame.latest_day.groupby(np.asarray(campaigns)).quantile(0.98)


def recency(frame, campaigns, reference):
    day = pd.Series(np.asarray(campaigns), index=frame.index).map(reference)
    gap = (day - frame.latest_day).clip(lower=0)
    return np.column_stack(
        [gap.lt(30), gap.lt(90), gap.lt(180), gap.lt(365), gap.ge(365), gap.ge(1095)]
    )


def contact(frame, campaign, known):
    channels = frame[additive.CHANNELS].to_numpy(float)
    email = frame[["base_email_corporate", "base_email_free", "base_email_none"]].to_numpy(float)
    step = frame.base_first_step
    groups = np.column_stack([step.eq(0), step.eq(1), step.gt(1)])
    cross = np.einsum("ni,nj->nij", channels, groups).reshape(len(frame), 9)
    channel_mail = np.einsum("ni,nj->nij", channels, email).reshape(len(frame), 9)
    general = 2 * np.column_stack([channel_mail, cross[:, 1:3]])
    codes = known.get_indexer(campaign)
    idx = np.flatnonzero(codes >= 0)
    one = sparse.csr_matrix((np.ones(len(idx)), (idx, codes[idx])), shape=(len(frame), len(known)))
    return general, sparse.hstack([one.multiply(2 * col[:, None]) for col in cross.T], format="csr")


@dataclass
class State:
    shared: response.Transform
    days: pd.Series


def design(frame, campaigns, state=None):
    base, shared = response.design(frame, campaigns, state.shared if state else None)
    if state is None:
        state = State(shared, reference_days(frame, campaigns))
    common, local = contact(frame, campaigns, shared.sizes.index)
    valid = frame.base_has_profile.eq(1) & frame.profile_followers_missing.eq(0)
    value = frame.base_followers_log.where(valid)
    staff = frame.profile_company_staff_log
    audience = (value.where(value.gt(0)) - 7.3).clip(-2, 2).fillna(0)
    company = np.column_stack(
        [
            staff.le(3),
            staff.gt(7),
            staff.ge(9),
            staff.between(3, 5),
            audience * frame.base_has_title,
            audience * frame.base_has_country,
            audience * frame.base_has_industry,
            audience * frame.base_email_free,
            audience * frame.base_email_corporate,
        ]
    )
    out = [
        base,
        recency(frame, campaigns, state.days),
        frame[["other_source"]].to_numpy(),
        common,
        local,
        frame[CAREER].fillna(0).to_numpy(),
        frame[SKILLS].fillna(0).to_numpy(),
        np.column_stack([value.gt(np.log1p(n)) for n in BREAKS]),
        company,
    ]
    return sparse.hstack(out, format="csr", dtype=np.float64), state
