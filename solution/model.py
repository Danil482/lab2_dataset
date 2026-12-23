"""Within-campaign ranking with optional retrospective campaign membership features."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from baseline import SETTINGS

from .profiling import boost_choice, cohorts, engagement, intersections, neighbors, peer


def raw_scores(table, fit, query, titles, skills, texts, vectors, *, graph: bool):
    """Fit on labeled recipients, score disjoint recipients without their outcomes."""
    if (
        "label" in query
        or set(table) & {"label", "campaign", "pair", "split", "person"}
        or not table.index.is_unique
        or not fit.index.intersection(query.index).empty
        or fit.person.isin(query.person).any()
        or any(
            not part.index.is_unique
            or part[["person", "campaign"]].isna().any().any()
            or part.duplicated(["person", "campaign"]).any()
            for part in (fit, query)
        )
    ):
        raise ValueError("Expected distinct recipients, unlabeled queries and label-free features")
    with threadpool_limits(1):
        train_x, state = engagement.design(table.loc[fit.index], fit.campaign)
        query_x, _ = engagement.design(table.loc[query.index], query.campaign, state)
        topics = cohorts.fit(fit.campaign, texts)
        campaigns = pd.concat([fit.campaign, query.campaign])
        interactions = cohorts.block(table.loc[campaigns.index], campaigns, topics)
        blocks = [sparse.vstack([train_x, query_x]), sparse.csr_matrix(interactions)]
        if graph:
            # Other contacts in this release may postdate the current first message.
            extra = intersections.blocks(table, fit, query)
            blocks.extend([extra["base"], 1.5 * extra["joint"], extra["medium"], extra["groups"]])
        matrix = sparse.hstack(blocks, format="csr")
        reference, scores = engagement.pooled(
            matrix[: len(fit)], matrix[len(fit) :], fit, query, state
        )

        title, semantic = neighbors.correction(fit, query, reference, titles, vectors)
        scores += title
        scores += peer.correction(fit, query, skills)
        scores += semantic
        if graph:
            # Initialize the trees with the simpler model, before topic or graph features.
            initial, base = engagement.pooled(train_x, query_x, fit, query, state)
            scores += boost_choice.correction(table, fit, query, state.state, initial, base)
        if not scores.index.equals(query.index) or not np.isfinite(scores).all():
            raise ValueError("Invalid scores")
        return scores


def midranks(scores, campaigns):
    """Average ties, then center the rank within its interval of width 1/n."""
    groups = scores.groupby(campaigns, sort=False)
    return (groups.rank(method="average") - 0.5) / groups.transform("size")


def predict(table, fit, query, titles, skills, texts, vectors, *, graph: bool):
    """Combine the two ranks within each campaign of a single query split."""
    choice = raw_scores(table, fit, query, titles, skills, texts, vectors, graph=graph)
    with threadpool_limits(1):
        x = table.filter(regex="^base_")
        model = HistGradientBoostingClassifier(**SETTINGS).fit(x.loc[fit.index], fit.label)
        baseline = pd.Series(model.predict_proba(x.loc[query.index])[:, 1], index=query.index)
    # Eliminate one-ulp discrepancies between equal weighted votes.
    return (
        0.8 * midranks(choice, query.campaign) + 0.2 * midranks(baseline, query.campaign)
    ).round(12)
