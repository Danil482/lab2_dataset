from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components


@dataclass
class Audience:
    stats: pd.DataFrame
    campaign: np.ndarray
    cluster: np.ndarray
    membership: np.ndarray


def person_context(pairs, leads):
    features = pd.DataFrame(index=pairs.index)
    person = pairs.person
    features["exposure"] = person.groupby(person).transform("size")
    peers = (features.exposure - 1).clip(lower=1)
    for col in ("title", "country", "industry", "invite", "dm", "corp", "first_step"):
        total = leads[col].groupby(person).transform("sum")
        features["other_" + col] = total - leads[col]
        features["delta_" + col] = features["other_" + col] / peers - leads[col]
    features["other_social"] = features.other_invite + features.other_dm
    features["title_lost"] = (leads.title == 0) & (features.other_title > 0)
    features["only_title"] = (leads.title == 1) & (features.other_title == 0)
    features["only_social"] = (features.other_social == 0) & ((leads.invite + leads.dm) > 0)
    for col in ("lead_title", "lead_industry", "lead_country", "first_channel", "first_step"):
        matches = pairs.groupby(["person", col]).pair.transform("size")
        features[col + "_fraction"] = matches / features.exposure
        features[col + "_distinct"] = pairs[col].groupby(person).transform("nunique")
    return features.astype(float)


def list_graph(pairs, leads, fit):
    person_id, people = pd.factorize(pairs.person, sort=True)
    campaign_id, campaigns = pd.factorize(pairs.campaign, sort=True)
    membership = np.zeros((len(people), len(campaigns)), np.float64)
    membership[person_id, campaign_id] = 1
    training = membership[np.unique(person_id[fit])]
    common = training.T @ training
    totals = common.diagonal()
    group_sim = common / np.maximum(1, totals[:, None] + totals - common)
    _, group = connected_components(group_sim >= .50, directed=False)

    features = pd.DataFrame(index=pairs.index)
    features["list_size"] = totals[campaign_id]
    present = membership[person_id]
    inside = present.copy()
    inside[np.arange(len(pairs)), campaign_id] = 0
    outside = 1 - present

    is_training = np.zeros((len(pairs), 1))
    is_training[fit] = 1
    shared = common[campaign_id] - is_training * present
    own_size = totals[campaign_id, None] - is_training
    other_size = totals - is_training * present
    jaccard = shared / np.maximum(1, own_size + other_size - shared)
    fraction = shared / np.maximum(1, own_size)
    reverse = shared / np.maximum(1, other_size)

    for name, weight in [("jac", jaccard), ("out", fraction), ("in", reverse)]:
        yes = weight * inside
        no = weight * outside
        features[name + "_nearest"] = yes.max(1)
        features[name + "_skipped"] = no.max(1)
        features[name + "_contrast"] = yes.max(1) - no.max(1)
        features[name + "_mass"] = (yes ** 2).sum(1)
        features[name + "_lost"] = (no ** 2).sum(1)
        features[name + "_mean"] = yes.sum(1) / np.maximum(1, inside.sum(1))

    features["nearby"] = ((jaccard > .5) * inside).sum(1)
    features["far"] = ((jaccard < .1) * inside).sum(1)
    features["rare_edges"] = ((shared < 5) * inside).sum(1)
    features["imbalance"] = ((reverse - fraction) * inside).sum(1)
    features["novelty"] = -np.sum(np.log((shared + 1) / (own_size + 2)) * inside, axis=1)
    features["density"] = np.sum(inside * (1 + np.log1p(other_size)), axis=1)

    related = jaccard * inside
    for name in ("title", "industry", "country", "dm", "invite"):
        flags = np.zeros_like(membership)
        flags[person_id, campaign_id] = leads[name].to_numpy()
        same = (flags[person_id] == leads[name].to_numpy()[:, None])
        features[name + "_changed"] = (related * ~same).max(1)
        features[name + "_support"] = (related * same).sum(1)
        features[name + "_neighbours"] = (related * flags[person_id]).sum(1) / (.1 + related.sum(1))
    return Audience(features, campaign_id, group[campaign_id], inside)


def segment_scores(pairs, features, graph, fit, target):
    leads = features.leads
    history = features.history
    groups = pd.DataFrame({
        "family": graph.cluster,
        "campaign": graph.campaign,
        "near": graph.stats.jac_nearest >= .5,
        "has_role": leads.title + history.other_title > 0,
        "title": leads.title,
        "industry": leads.industry,
        "profile": leads.has_profile,
        "fields": leads.fields,
        "other_dm": history.other_dm > 0,
        "kind": pairs.lead_email,
        "count": np.digitize(history.exposure, [2, 4, 8, 12, 14]),
        "missing": history.title_lost,
    })
    replies = pairs.label.loc[fit]
    expected = replies.groupby(pairs.campaign[fit]).transform("mean")
    train = groups.loc[fit].assign(replies=replies, expected=expected)
    segments = [
        ["family", "near", "title", "has_role"],
        ["family", "near", "fields", "has_role", "other_dm"],
        ["campaign", "near", "industry", "kind"],
        ["family", "count", "missing"],
        ["family", "near", "title", "industry", "profile"],
    ]
    terms, gaps = [], []
    for keys in segments:
        stats = train.groupby(keys)[["replies", "expected"]].sum()
        joined = groups.loc[target, keys].join(stats, on=keys).fillna(0)
        actual = joined.replies.to_numpy()
        expected = joined.expected.to_numpy()
        ratio = np.log((actual + 1) / (expected + 1))
        gap = (actual - expected) / np.sqrt(expected + 1)
        terms.append(ratio * np.minimum(1, np.abs(gap) / 2))
        gaps.append(gap)

    average = np.column_stack(terms).mean(axis=1)
    deficit = np.minimum(np.column_stack(gaps).min(axis=1) + 1, 0)
    return average, deficit
