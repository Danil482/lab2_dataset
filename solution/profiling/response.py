"""Campaign-weighted choice model. Campaign-specific slopes on missingness."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from . import additive


@dataclass
class Transform:
    base: tuple
    sizes: pd.Series
    mean: np.ndarray
    activity_mean: pd.Series
    activity_scale: pd.Series


def size_effect(campaign, sizes):
    """Saturating exposure to a large lead list, estimated on fit rows only."""
    n = pd.Series(np.asarray(campaign)).map(sizes).fillna(0).to_numpy()
    return np.clip((n - 500) / 500, 0, 1)


def design(frame, campaign, state=None):
    base, fitted = additive._design(frame, None if state is None else state.base)
    sizes = pd.Series(np.asarray(campaign)).value_counts() if state is None else state.sizes
    large = size_effect(campaign, sizes)
    title = frame.base_has_title
    country = frame.base_has_country
    industry = frame.base_has_industry
    logged = frame.base_followers_log
    valid = frame.base_has_profile.eq(1) & frame.profile_followers_missing.eq(0) & logged.gt(0)
    audience = logged.where(valid, 7.3) - 7.3
    step = frame.base_first_step.fillna(0)
    # With a common ridge penalty, upscaling weakens shrinkage on a sparse interaction.
    extra = np.column_stack(
        [
            3 * frame[additive.CHANNELS],
            frame.base_email_none,
            country,
            industry,
            audience.clip(-1, 1),
            audience.clip(-1.7, 1.7),
            valid,
            frame.base_n_skills.fillna(0).clip(0, 50) / 20,
            np.log1p(frame.profile_positions_span_months).fillna(5),
            np.log1p(frame.profile_completed_tenure_months).fillna(3),
            step.gt(0),
            np.log1p(step),
            3 * large * title,
        ]
    ).astype(float)
    activity = pd.DataFrame(
        {
            "discussion": np.log1p(20 * frame.post_comments_to_reactions),
            "endorsements": np.log1p(frame.profile_endorsed_skills),
        }
    )
    if state is None:
        state = Transform(
            fitted,
            sizes,
            extra.mean(axis=0),
            activity.mean().fillna(0),
            activity.std().fillna(1).clip(lower=0.05),
        )
    extra -= state.mean
    z = ((activity - state.activity_mean) / state.activity_scale).clip(-2, 2).fillna(0)
    flags = np.column_stack(
        [frame.msg_first_words.isna(), frame.lead_role.eq("missing") & title.eq(1)]
    )

    blocks = [base, extra, z, flags]
    # Joint missingness may mark a different source of leads within a campaign.
    blocks.extend(
        [
            country * (1 - title),
            country * (1 - industry),
            industry * title,
            large * industry,
            large * country * (1 - title),
            large * frame.base_has_profile,
            frame.base_first_email * country,
            frame.base_email_free * large,
        ]
    )
    matrix = np.column_stack(blocks).astype(float)
    # Unseen campaigns have no deviations from shared slopes.
    codes = sizes.index.get_indexer(campaign)
    idx = np.flatnonzero(codes >= 0)
    groups = sparse.csr_matrix(
        (np.ones(len(idx)), (idx, codes[idx])), shape=(len(frame), len(sizes))
    )
    fields = (title, industry, country, frame.base_has_profile)
    effects = [groups.multiply(2 * col.to_numpy()[:, None]) for col in fields]
    return sparse.hstack([sparse.csr_matrix(matrix), *effects], format="csr"), state
