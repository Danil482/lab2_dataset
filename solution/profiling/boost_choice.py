"""Shallow LightGBM trees for a campaign-conditional response model."""

import numpy as np
import pandas as pd

from . import activity, additive, engagement, quality, rhythm

FIELDS = [
    *additive.CHANNELS,
    "base_first_step",
    "base_email_corporate",
    "base_email_free",
    "base_email_none",
    "base_has_title",
    "base_has_country",
    "base_has_industry",
    "base_title_len",
    "base_title_senior",
    "base_title_manager",
    "lead_title_words",
    "base_has_profile",
    "other_source",
    "base_premium",
    "base_followers_log",
    "profile_followers_missing",
    "profile_company_staff_log",
    "profile_current_positions",
    "profile_positions_span_months",
    "profile_completed_tenure_months",
    "base_n_positions",
    "base_n_skills",
    "base_summary_len",
    "base_headline_len",
    "profile_endorsed_skills",
    "post_feed_size",
    "post_has_own",
    "post_reshare_share",
    "base_n_own_posts",
    "post_comments_to_reactions",
    "base_posts_per_30_days",
    "base_comments_mean",
    "base_reactions_log_mean",
    "post_active_days",
    "post_zero_interaction_share",
    "msg_first_words",
    "msg_first_added_share",
    "msg_title_coverage",
    "profile_title_coverage",
    *activity.CAREER,
    *activity.SKILLS,
    *engagement.TOPICS,
    *quality.COLUMNS,
    *rhythm.GAPS,
    *rhythm.ENGAGEMENT,
]


class ChoiceLoss:
    """Negative log softmax per reply, weighted by campaign size and capped per recipient."""

    def __init__(self, fit):
        codes, campaigns = pd.factorize(fit.campaign)
        if (codes < 0).any():
            raise ValueError("Missing training campaign")
        y = engagement.targets(fit.label, fit.person)
        negatives = np.bincount(codes) - np.bincount(codes, weights=fit.label)
        mass = np.bincount(codes, weights=y)
        weight = np.sqrt(negatives)
        if weight @ mass:
            # Keep regularization on the scale of the effective number of replies.
            weight *= mass[negatives > 0].sum() / (weight @ mass)
        self.group = codes
        self.n_groups = len(campaigns)
        self.total = (mass * weight)[codes]
        self.observed = y * weight[codes]

    def __call__(self, scores, dataset):
        """Return the exact gradient and diagonal of the full softmax Hessian."""
        peak = np.full(self.n_groups, -np.inf)
        np.maximum.at(peak, self.group, scores)
        p = np.exp(scores - peak[self.group])
        p /= np.bincount(self.group, weights=p)[self.group]
        expected = self.total * p
        return expected - self.observed, expected * (1.0 - p)


def _features(frame, campaigns, state):
    """Use only the fitted campaign reference dates, sizes and numeric pair features."""
    data = frame.reindex(columns=FIELDS).astype(float)
    data.loc[
        frame.profile_followers_missing.eq(1) | frame.base_has_profile.eq(0), "base_followers_log"
    ] = np.nan
    data["days_since_post"] = (campaigns.map(state.days) - frame.latest_day).clip(lower=0)
    data["campaign_size"] = campaigns.map(state.shared.sizes).fillna(0.0)
    return data.replace([np.inf, -np.inf], np.nan)


def correction(table, fit, query, state, offset, pooled):
    """LightGBM excludes the initial margin from its raw prediction."""
    loss = ChoiceLoss(fit)
    if not loss.total.any() or len(fit) < 24:
        return np.zeros(len(query))
    x = _features(table.loc[fit.index], fit.campaign, state)
    q = _features(table.loc[query.index], query.campaign, state)
    valid = x.nunique(dropna=False).gt(1)
    if not valid.any():
        return np.zeros(len(query))

    import lightgbm as lgb

    params = {
        "objective": loss,
        "metric": "None",
        "seed": 42,
        "deterministic": True,
        "num_threads": 1,
        "force_col_wise": True,
        "verbosity": -1,
        "feature_pre_filter": False,
        "max_bin": 31,
        "learning_rate": 0.045,
        "max_depth": 3,
        "num_leaves": 5,
        "min_data_in_leaf": max(12, min(len(x) // 40, 160)),
        "min_sum_hessian_in_leaf": 2.0,
        "lambda_l2": 10.0,
        "lambda_l1": 0.25,
        "feature_fraction": 0.8,
    }
    train = lgb.Dataset(
        x.loc[:, valid].to_numpy(dtype=np.float32),
        label=loss.observed,
        init_score=offset.to_numpy(),
    )
    model = lgb.train(params, train, num_boost_round=56)
    delta = model.predict(q.loc[:, valid].to_numpy(dtype=np.float32), raw_score=True, num_threads=1)
    return (pooled + delta) - pooled
