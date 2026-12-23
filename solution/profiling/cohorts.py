"""Pair occupational fields with the topics of a campaign's planned templates."""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from kairos_outreach.data import load_campaigns

from . import activity, documents, features

ROLES = [
    "level_owner",
    "level_executive",
    "level_director",
    "role_marketing",
    "role_sales",
    "role_engineering",
    "role_recruiting",
]
WIDTH = 8


def templates(data):
    """Use only the planned, cleaned text, without recipient-specific additions."""
    return {
        k: " ".join(features._words(documents._sequence(v)))
        for k, v in load_campaigns(data).items()
    }


def fit(campaigns, texts):
    """Fit the topic basis on one template per campaign represented in the fit fold."""
    keys = pd.Series(np.asarray(campaigns)).value_counts().index
    samples = [texts[k] for k in keys]
    result = pd.DataFrame(0.0, index=keys, columns=range(WIDTH))
    vec = TfidfVectorizer(min_df=2, sublinear_tf=True, ngram_range=(1, 2), max_features=1000)
    analyze = vec.build_analyzer()
    counts = Counter(token for doc in samples for token in set(analyze(doc)))
    if max(counts.values(), default=0) < 2:
        return result
    x = vec.fit_transform(samples).toarray()
    if not np.ptp(x, axis=0).any():
        return result
    n = min(WIDTH, *x.shape)
    with threadpool_limits(limits=1):
        result.iloc[:, :n] = PCA(n_components=n, svd_solver="full").fit_transform(x)
    return result


def design(frame, campaigns, state):
    """Unknown campaigns use the original model's slopes without a correction."""
    z = state.reindex(np.asarray(campaigns)).fillna(0.0).to_numpy()
    staff = (frame.profile_company_staff_log - 4).clip(-4, 4) / 3
    x = np.column_stack([frame[ROLES].fillna(0), staff.fillna(0)]).astype(float)
    if len(frame) != len(z):
        raise ValueError("Expected a campaign for every row")
    return (z[:, :, None] * x[:, None, :]).reshape(len(frame), WIDTH * x.shape[1])


def block(frame, campaigns, state):
    """Scale topic interactions and allow separate slopes when the lead title is absent."""
    topics = design(frame, campaigns, state)
    missing = frame.base_has_title.eq(0).to_numpy()[:, None]
    career = frame[activity.CAREER].fillna(0.0).to_numpy(float)
    return np.column_stack([1.5 * topics, 0.7 * career * missing])
