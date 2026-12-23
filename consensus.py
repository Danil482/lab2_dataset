"""Rank recipients with the original ensemble, cohort offsets or engagement refinement"""

from __future__ import annotations

import argparse
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold

from baseline import SETTINGS
from kairos_outreach.audience import Audience
from kairos_outreach.cohorts import cohort_adjustment, reachability_adjustment
from kairos_outreach.data import DATA_DIR
from kairos_outreach.engagement import correction_features, engagement_adjustment, fit_correction
from kairos_outreach.features import build
from kairos_outreach.metric import campaign_counts, within_campaign_auc
from ranker import inputs, predict_models
from solution import TEXT_FIELDS, numeric_inputs, text_columns, text_vectors


def text_score(rows, train, table, docs):
    # The original solution selected zero weight for its lexical classifier
    corpus = dict.fromkeys(chain.from_iterable(docs.loc[train, field] for field in TEXT_FIELDS))
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=40_000, sublinear_tf=True)
    vectorizer.fit(corpus)
    features = numeric_inputs(table, docs, text_vectors(docs, vectorizer))
    model = HistGradientBoostingClassifier(**SETTINGS).fit(features[train], rows.label[train])
    return model.predict_proba(features[~train])[:, 1]


def person_folds(rows, seed):
    people = np.unique(rows.person)
    for _, valid in KFold(4, shuffle=True, random_state=seed).split(people):
        yield ~rows.person.isin(people[valid]).to_numpy()


def component_scores(rows, train, table, docs, audience):
    held = rows.loc[~train]
    predictions = predict_models(rows, train, True, ("blend", "contextual"), audience=audience)
    scores = pd.DataFrame({
        "original": text_score(rows, train, table, docs),
        "audience": predictions["blend"],
        "career": predictions["contextual"],
    }, index=held.index)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Non-finite component prediction")
    ranks = scores.groupby(held.campaign).rank(pct=True)
    lower = np.minimum(ranks.audience, ranks.career)
    upper = np.maximum(ranks.audience, ranks.career)
    scores["prior"] = ranks.original + .75 * (lower**4 - (1 - upper)**4)
    scores["adjustment"] = cohort_adjustment(rows, train, audience=audience)
    scores["base"] = scores.prior + scores.adjustment
    return scores


def train_correction(rows, table, docs):
    """Fit the second stage on predictions for people excluded from every first-stage fit"""
    blocks, labels, groups, offsets = [], [], [], []
    for fold, fit in enumerate(person_folds(rows, seed=42)):
        held = rows.loc[~fit]
        scores = component_scores(rows, fit, table, docs, Audience.from_rows(rows, fit))
        blocks.append(correction_features(held, scores))
        labels.append(held.label.to_numpy())
        # Never compare scores made by different fitted models
        groups.append((held.campaign + f"_{fold}").to_numpy())
        offsets.append(scores.base.to_numpy())
    return fit_correction(np.vstack(blocks), np.concatenate(labels), np.concatenate(groups),
                          np.concatenate(offsets))


def consensus(rows, train, table, docs, *, cohorts=False, engagement=False):
    audience = Audience.from_rows(rows, train)
    scores = component_scores(rows, train, table, docs, audience)
    if not engagement:
        return scores.base if cohorts else scores.prior

    held = rows.loc[~train]
    beta = train_correction(rows.loc[train], table.loc[train], docs.loc[train])
    residual = correction_features(held, scores) @ beta
    # Keep half the fitted change on the original score scale and limit large reversals
    correction = np.clip(residual / 6, -.15, .15)
    score = (scores.base + correction + engagement_adjustment(held)
             + reachability_adjustment(rows, train, audience))
    if not np.isfinite(score).all():
        raise ValueError("Non-finite engagement score")
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cohorts", action="store_true", help="Adjust ranks using training cohort reply rates")
    parser.add_argument("--engagement", action="store_true",
                        help="Include cohort offsets, engagement signals and cross-fitted reranking")
    parser.add_argument("--cv", type=int, metavar="SEED", help="Run four person-disjoint train folds")
    args = parser.parse_args()
    rows = inputs(args.data, "train" if args.cv is not None else args.split, engagement=args.engagement)
    table = build(args.data).set_index("pair").loc[rows.pair].reset_index()
    docs = text_columns(rows, args.data)

    def score_for(train):
        return consensus(rows, train, table, docs, cohorts=args.cohorts, engagement=args.engagement)

    if args.cv is not None:
        total = np.zeros(2)
        for train in person_folds(rows, args.cv):
            score = score_for(train)
            held = rows[~train]
            counts = campaign_counts(held.label, score, held.campaign)
            total += counts[["concordant", "twos"]].sum().to_numpy()
        print(f"Train CV AUC {total[0] / total[1]:.6f}")
        return

    train = rows.split.eq("train").to_numpy()
    score = score_for(train)
    held = rows[~train]
    if args.split == "val":
        print(f"Validation AUC {within_campaign_auc(held.label, score, held.campaign):.6f}")
    name = "consensus_cohorts" if args.cohorts else "consensus"
    if args.engagement:
        name = "consensus_engagement"
    output = args.output or Path(__file__).parent / "results" / "predictions" / f"{name}_{args.split}.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    held[["pair"]].assign(score=score).to_csv(output, index=False)
    print(f"Wrote {len(held)} predictions to {output}")


if __name__ == "__main__":
    main()
