"""Conversation, planned outreach, and out-of-fold features for offline ranking"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from kairos_outreach.pairwise import pairwise_fit

ROLE_WORDS = re.compile(r"\b(?:leading|leader|director|role|head|founder)\b", re.I)


def discussion(own: pd.DataFrame) -> pd.Series:
    """Compare discussion on recent and historical posts to a 1:16 reference rate"""
    def log_ratio(posts):
        totals = posts.groupby("author")[["comments", "reactions"]].sum()
        return np.log((totals.comments + .5) / (totals.reactions / 16 + .5))

    recent = own.sort_values("posted_at", ascending=False, kind="stable").groupby("author").head(8)
    return np.tanh((log_ratio(recent) + log_ratio(own)) / 2)


def _plan(steps, first_step):
    channels = {s["channel"] for s in steps}
    email = "email" in channels
    invite = "linkedin_invite" in channels
    message = "linkedin_message" in channels
    direct = any(s["channel"] == "linkedin_message" and not s["branch"] for s in steps)
    combined = invite and message
    if combined:
        kind = "invite_and_message"
    elif invite and not email:
        kind = "invite"
    elif message and not email:
        kind = "message"
    elif not invite and not message:
        kind = "email"
    elif direct:
        kind = "email_and_message"
    else:
        kind = "mixed"

    planned = next((s["channel"] for s in steps if s["step"] == first_step), None)
    generic = 0
    if combined:
        opening = steps[0]["text"] or ""
        note = next(s["text"] or "" for s in steps if s["channel"] == "linkedin_invite")
        generic = 2 if "⟨RECIPIENT⟩" not in opening else (
            int("⟨ORG⟩" in opening) + int(bool(ROLE_WORDS.search(note)))
        )
    return kind, combined, direct, planned, generic


def plan_features(rows: pd.DataFrame, data: Path) -> pd.DataFrame:
    """Use the full planned sequence and the separately supplied first contact"""
    starts = dict(zip(rows.pair, rows.first_step))
    records = {}
    with (data / "sequences.jsonl").open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            sequence = json.loads(line)
            pair = sequence["pair"]
            if pair in starts:
                records[pair] = _plan(sequence["steps"], starts[pair])
    if len(records) != len(starts):
        raise ValueError("Missing planned sequences for some recipients")
    result = pd.DataFrame.from_dict(records, orient="index",
                                    columns=["plan_kind", "combined", "direct", "planned", "generic"])
    return result.reindex(rows.pair).set_axis(rows.index)


def engagement_adjustment(rows: pd.DataFrame) -> pd.Series:
    corporate = rows.lead_email.eq("corporate")
    channel = (rows.invite * rows.planned.eq("email")
               - rows.invite * rows.planned.eq("linkedin_message") * ~corporate
               + rows.message * corporate + rows.email * rows.no_email)
    # A missing or zero follower count is less informative for an author in Kairos
    unknown = rows.in_kairos * rows.followers_log.eq(0)
    return .75 * channel - .30 * rows.generic + .20 * unknown + .15 * rows.discussion.fillna(0)


def correction_features(rows: pd.DataFrame, scores: pd.DataFrame) -> np.ndarray:
    """Measure disagreement between rankers in the context of a recipient's list"""
    columns = ["original", "audience", "career"]
    margins = scores[columns].copy()
    p = margins.original.clip(1e-6, 1 - 1e-6)
    margins["original"] = np.log(p / (1 - p))
    ranks = margins.groupby(rows.campaign).rank(pct=True) - .5
    centered = margins - margins.groupby(rows.campaign).transform("mean")
    core = np.column_stack([ranks, centered.clip(-4, 4), scores.adjustment])

    contacts = rows.groupby("person")
    count = contacts.campaign.transform("size")
    context = np.column_stack([
        rows.has_title, rows.has_industry, rows.has_profile, rows.free, rows.email,
        contacts.message.transform("sum").gt(rows.message),
        contacts.invite.transform("sum").gt(rows.invite),
        count.eq(1), count.gt(6), scores.adjustment.abs().gt(.01), rows.combined, rows.direct,
    ]).astype(float)
    interactions = (core[:, :, None] * context[:, None, :]).reshape(len(rows), -1)
    return np.column_stack([core, interactions])


def fit_correction(features, labels, groups, base):
    """Learn a residual on out-of-fold scores, keeping the previous ranking as an offset"""
    return pairwise_fit(sparse.csr_matrix(features), labels, groups, penalty=24, exponent=.65,
                        offset=3 * base)
