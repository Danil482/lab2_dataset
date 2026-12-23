"""Standardize continuous columns and encode roles using train only."""

import numpy as np
from sklearn.preprocessing import OneHotEncoder

RIDGE = 0.02
COUNTS = [
    "base_title_len",
    "base_n_positions",
    "base_n_skills",
    "base_summary_len",
    "post_feed_size",
    "base_posts_per_30_days",
    "base_comments_mean",
]
CONTINUOUS = COUNTS + [
    "base_followers_log",
    "profile_company_staff_log",
    "base_reactions_log_mean",
    "post_reshare_share",
]
FLAGS = ["base_email_corporate", "base_email_free", "base_premium", "post_has_own"]
CHANNELS = ["base_first_email", "base_first_linkedin_invite", "base_first_linkedin_message"]
CATEGORIES = ["lead_role", "lead_level"]


def _design(frame, state=None):
    """Learn scaling and title categories only on the training fold."""
    values = frame.reindex(columns=CONTINUOUS).astype(float).replace([np.inf, -np.inf], np.nan)
    values[COUNTS] = np.log1p(values[COUNTS].clip(lower=0))
    available = frame.get("base_has_profile", values.base_followers_log.notna()).eq(1)
    # The official baseline encodes an unreported follower count as log1p(0).
    unknown = frame.get("profile_followers_missing", values.base_followers_log.isna()).eq(1)
    values.loc[~available | unknown, "base_followers_log"] = np.nan
    missing = np.column_stack(
        [
            ~available,
            available & values.base_followers_log.isna(),
            available & values.profile_company_staff_log.isna(),
        ]
    )
    titles = frame.reindex(columns=CATEGORIES).astype("string").fillna("missing")
    if state is None:
        center = values.mean().fillna(0)
        scale = values.std(ddof=0).fillna(1).clip(lower=0.25)
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=12)
        state = center, scale, encoder.fit(titles)
    center, scale, encoder = state
    x = ((values - center) / scale).clip(-3, 3).fillna(0)
    flags = frame.reindex(columns=FLAGS).fillna(0).to_numpy(dtype=float)
    channels = frame.reindex(columns=CHANNELS).fillna(0).to_numpy(dtype=float)
    design = np.column_stack(
        [
            x,
            flags,
            encoder.transform(titles),
            missing,
            channels,
            channels * missing[:, :1],
            channels * x[["base_followers_log"]].to_numpy(),
        ]
    )
    return design, state
