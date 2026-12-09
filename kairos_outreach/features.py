"""The baseline's columns: what the release says about a pair without reading any text or media.

- the first contact: its channel and its step;
- the lead's own list fields: whether a title, an industry and a country are filled, the
  title's length and seniority, the kind of e-mail;
- the profile: whether there is one, followers, positions, schools, skills, languages,
  premium, the lengths of headline and summary;
- the posts before the first message: how many, how many of them the person's own, their
  reactions, comments and reposts, how often the person posted, the share of each format.

No word of a title, headline, summary, post or message is read, beyond counting characters
and matching a few seniority words in the title.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from kairos_outreach.data import DATA_DIR, load_pairs, load_people, load_posts, load_profile

SENIOR = re.compile(r"\b(?:founder|co-?founder|owner|ceo|cto|cmo|coo|cfo|chief|president|"
                    r"partner|director|head|vp|vice president|principal)\b", re.IGNORECASE)
MANAGER = re.compile(r"\b(?:manager|lead|supervisor)\b", re.IGNORECASE)
FORMATS = ("article", "document", "image", "linkedInVideo", "poll", "post")


def profile_columns(author: str, data_dir) -> dict:
    p = load_profile(author, data_dir)
    return {
        "followers_log": np.log1p(p.get("followers") or 0),
        "n_positions": len(p.get("fullPositions") or p.get("position") or []),
        "n_schools": len(p.get("educations") or []),
        "n_skills": len(p.get("skills") or []),
        "n_languages": len(p.get("languages") or []),
        "premium": int(bool(p.get("isPremium"))),
        "headline_len": len(p.get("headline") or ""),
        "summary_len": len(p.get("summary") or ""),
    }


def post_columns(posts: pd.DataFrame) -> pd.DataFrame:
    own = posts[posts["own"]].copy()
    own["reactions_log"] = np.log1p(own["reactions"])
    g = own.groupby("author")
    out = pd.DataFrame({
        "n_own_posts": g.size(),
        "reactions_log_mean": g["reactions_log"].mean(),
        "reactions_log_max": g["reactions_log"].max(),
        "comments_mean": g["comments"].mean(),
        "reposts_mean": g["reposts"].mean(),
        "text_len_mean": g["text_len"].mean(),
    })
    span_days = (g["posted_at"].max() - g["posted_at"].min()) / 86_400_000
    out["posts_per_30_days"] = out["n_own_posts"] / (span_days.clip(lower=30) / 30)
    for fmt in FORMATS:
        out[f"share_{fmt}"] = g["content_type"].apply(lambda s, f=fmt: float((s == f).mean()))
    out["n_posts_with_reposts"] = posts.groupby("author").size()
    return out


def build(data_dir=DATA_DIR) -> pd.DataFrame:
    """One row per pair: the pair's key columns, then the numeric columns."""
    pairs = load_pairs(data_dir)
    people = load_people(data_dir).set_index("person")
    authors = [p for p, row in people.iterrows() if row["has_profile"]]
    prof = pd.DataFrame({a: profile_columns(a, data_dir) for a in authors}).T
    posts = load_posts(data_dir)
    hist = post_columns(posts) if len(posts) else pd.DataFrame()

    X = pd.DataFrame(index=pairs.index)
    for ch in ("email", "linkedin_invite", "linkedin_message"):
        X[f"first_{ch}"] = (pairs["first_channel"] == ch).astype(int)
    X["first_step"] = pd.to_numeric(pairs["first_step"], errors="coerce")
    title = pairs["lead_title"].fillna("")
    X["has_title"] = (title.str.strip() != "").astype(int)
    X["title_len"] = title.str.len()
    X["title_senior"] = title.str.contains(SENIOR).astype(int)
    X["title_manager"] = title.str.contains(MANAGER).astype(int)
    X["has_industry"] = (pairs["lead_industry"].fillna("").str.strip() != "").astype(int)
    X["has_country"] = (pairs["lead_country"].fillna("").str.strip() != "").astype(int)
    for kind in ("corporate", "free", "none"):
        X[f"email_{kind}"] = (pairs["lead_email"] == kind).astype(int)
    X["has_profile"] = pairs["person"].map(people["has_profile"]).fillna(0).astype(int)
    X = X.join(pairs[["person"]].join(prof, on="person").drop(columns="person"))
    if len(hist):
        X = X.join(pairs[["person"]].join(hist, on="person").drop(columns="person"))
    keys = pairs[["pair", "person", "campaign", "split", "label"]]
    return pd.concat([keys, X.astype(float)], axis=1)
