"""Transfer unexplained responses between similar recipients in the same campaign."""

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def read_vectors(work, index):
    """BGE-M3 recipient vectors, excluding message and interaction coordinates."""
    with np.load(work / "embeddings.npz", allow_pickle=False) as pack:
        keys = pd.Index(pack["pair"])
        if not keys.is_unique or not index.is_unique:
            raise ValueError("Duplicate embedding key")
        ix = keys.get_indexer(index)
        if (ix < 0).any():
            raise ValueError("Missing recipient embedding")
        values = np.hsplit(pack["X"], 3)[0][ix]
    return pd.DataFrame(values, index=index)


def _titles(fit, query):
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=27000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    unique = fit.drop_duplicates()
    if len(unique) < 3:
        return None
    try:
        vectorizer.fit(unique)
    except ValueError as exc:
        if "empty vocabulary" in str(exc) or "After pruning" in str(exc):
            return None
        raise
    return vectorizer.transform(fit), vectorizer.transform(query)


def _centered(fit, query):
    # Keep a missing vector exactly zero after subtracting the fit mean.
    present = fit.any(axis=1)
    if present.any():
        center = fit[present].mean(axis=0)
        fit[present] -= center
        query[query.any(axis=1)] -= center
    return normalize(fit), normalize(query)


def correction(fit, query, fit_margin, titles, vectors):
    """Add both returned Series to the raw pooled margin, before ranking.

    Both frames are indexed by pair and contain campaign and person. Only fit
    supplies labels. fit_margin is the pooled score on fit from a model trained
    exclusively on those rows. Use the same fit for the raw query score.
    Titles and vectors are indexed by pair and cover both frames.
    """
    if (
        not fit.index.is_unique
        or not query.index.is_unique
        or not len(fit)
        or not fit.index.intersection(query.index).empty
        or fit.person.isin(query.person).any()
    ):
        raise ValueError("Expected distinct pairs and person-disjoint fit and query rows")
    if (
        not fit.index.equals(fit_margin.index)
        or not np.isfinite(fit_margin).all()
        or not fit.label.isin([0, 1]).all()
    ):
        raise ValueError("Invalid training labels or misaligned margins")
    result = np.zeros(len(query))
    if not len(query):
        return (pd.Series(result, index=query.index), pd.Series(result, index=query.index))
    if not titles.index.is_unique or not vectors.index.is_unique:
        raise ValueError("Duplicate pair in neighbor inputs")
    words = _titles(titles.loc[fit.index].fillna(""), titles.loc[query.index].fillna(""))

    train_v, query_v = _centered(
        vectors.loc[fit.index].to_numpy(dtype=np.float32, copy=True),
        vectors.loc[query.index].to_numpy(dtype=np.float32, copy=True),
    )
    semantic = np.zeros(len(query))

    reference = fit.groupby("campaign", sort=False).indices
    labels = fit.label.to_numpy(float)
    margins = fit_margin.to_numpy(float)
    with threadpool_limits(limits=1):
        for campaign, rows in query.groupby("campaign", sort=False).indices.items():
            idx = reference.get(campaign)
            if idx is None or not labels[idx].any():
                continue
            # Expected reply mass has the same total as the observed campaign replies.
            residual = labels[idx] - labels[idx].sum() * softmax(margins[idx])
            if words is not None:
                similarity = (words[1][rows] @ words[0][idx].T).toarray()
                weights = softmax(similarity / 0.15, axis=1)
                nearby = (weights @ residual) * np.sqrt(len(idx))
                result[rows] += np.where(similarity.any(axis=1), nearby, 0.0)

            semantic[rows] = (query_v[rows] @ train_v[idx].T) @ residual
    return pd.Series(0.3 * result, index=query.index), pd.Series(0.3 * semantic, index=query.index)
