"""Fit outreach models on train, select by within-campaign AUC on val, and report test."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from baseline import SETTINGS as BASELINE_SETTINGS
from curve_report import CampaignIntervals, write_learning_curves
from kairos_outreach.data import DATA_DIR
from kairos_outreach.metric import campaign_counts, within_campaign_auc_ci
from model_search import SEED, TrialLog, search_catboost, search_sparse_text, tree_steps
from outreach_features import build_features
from ranking_diagnostics import (
    REFERENCE_BUDGET, REVIEW_BUDGETS, campaign_average_precision, choose_budgets, review_curve,
)
from results_summary import write_summary
from semantic_features import semantic_matches


NEGATIVES_PER_REPLY = 64
BLENDS = {
    "baseline_sparse": {"baseline": 0.75, "sparse_text": 0.25},
    "ensemble": {"baseline": 0.35, "ranker_text": 0.50, "sparse_text": 0.15},
}
OUT = Path(__file__).resolve().parent / "results"


def sample_comparisons(train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Draw training comparisons, weighting each by the number of negatives it represents."""
    rng = np.random.default_rng(SEED)
    pairs = []
    weights = []
    for _, group in train.groupby("campaign", sort=False):
        positives = group.index[group["label"].eq(1)].to_numpy()
        negatives = group.index[group["label"].eq(0)].to_numpy()
        count = min(len(negatives), NEGATIVES_PER_REPLY)
        if not count:
            continue
        for reply in positives:
            sampled = rng.choice(negatives, count, replace=False)
            pairs.extend((reply, no_reply) for no_reply in sampled)
            weights.extend([len(negatives) / count] * count)
    if not pairs:
        raise SystemExit("No (replier, non-replier) comparisons in train.")
    weights = np.asarray(weights)
    return np.asarray(pairs, dtype=np.int64), weights / weights.mean()


def fit_baseline(frame: pd.DataFrame, keys: pd.DataFrame, train_rows: pd.Index, log: TrialLog):
    model = HistGradientBoostingClassifier(**BASELINE_SETTINGS).fit(
        frame.loc[train_rows], keys.loc[train_rows, "label"],
    )
    steps = set(tree_steps(model.n_iter_))
    scores = {step: pred[:, 1] for step, pred in enumerate(model.staged_predict_proba(frame.loc[log.val.index]), 1)
              if step in steps}

    def predict(rows: pd.Index, step: int) -> np.ndarray:
        if step == model.n_iter_:
            return model.predict_proba(frame.loc[rows])[:, 1]
        staged = model.staged_predict_proba(frame.loc[rows])
        return next(islice(staged, step - 1, step))[:, 1]

    return log.record("baseline", "official", 1, model.n_iter_, "trees", BASELINE_SETTINGS, scores, predict,
                      fixed_step=model.n_iter_)


def fit_followers(frame: pd.DataFrame, log: TrialLog):
    followers = frame.reindex(columns=["followers_log"])["followers_log"].fillna(-1)

    def predict(rows: pd.Index, step: int) -> np.ndarray:
        return followers.loc[rows].to_numpy()

    return log.record("followers", "fixed", 1, 0, "reference", {}, {0: predict(log.val.index, 0)}, predict)


def blend_scores(campaigns: pd.Series, predictions: dict, weights: dict) -> np.ndarray:
    ranks = pd.DataFrame(predictions, index=campaigns.index).groupby(campaigns).rank(pct=True)
    return ranks.mul(pd.Series(weights)).sum(axis=1).to_numpy()


def fit_blend(name: str, weights: dict, moving: str, variants: dict, keys: pd.DataFrame, log: TrialLog):
    def predict(rows: pd.Index, step: int) -> np.ndarray:
        predictions = {model: variants[model].predict_at(rows, step if model == moving else variants[model].step)
                       for model in weights}
        return blend_scores(keys.loc[rows, "campaign"], predictions, weights)

    fixed_scores = {key: variants[key].validation for key in weights if key != moving}
    scores = {step: blend_scores(log.val["campaign"], {**fixed_scores, moving: score}, weights)
              for step, score in variants[moving].val_scores.items()}
    return log.record(name, "fixed-weights", 1, max(scores), "trees", {"weights": weights, "varying": moving},
                      scores, predict)


def evaluate(rows: pd.DataFrame, scores: np.ndarray) -> dict:
    if not np.isfinite(scores).all():
        raise ValueError("Every pair needs a finite score.")
    auc, lo, hi, campaigns = within_campaign_auc_ci(rows["label"], scores, rows["campaign"])
    if campaigns == 0:
        raise SystemExit(f"No comparable campaigns in {rows['split'].iloc[0]}.")
    ap, reference_ap = campaign_average_precision(rows, scores)
    return {"auc": auc, "ci95": [lo, hi], "campaigns": campaigns, "ap": ap, "constant_ap": reference_ap}


def delta_interval(rows: pd.DataFrame, selected: np.ndarray, baseline: np.ndarray) -> dict:
    actual = campaign_counts(rows["label"], selected, rows["campaign"])
    reference = campaign_counts(rows["label"], baseline, rows["campaign"])
    diff = (actual["concordant"] - reference["concordant"]).to_numpy()
    twos = actual["twos"].to_numpy()
    draws = np.random.default_rng(SEED).integers(0, len(twos), size=(1000, len(twos)))
    boot = diff[draws].sum(axis=1) / twos[draws].sum(axis=1)
    return {"auc_delta": float(diff.sum() / twos.sum()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}


def evaluate_models(rows: pd.DataFrame, scores: dict[str, np.ndarray], review: dict) -> dict:
    metrics = {}
    intervals = CampaignIntervals(rows)
    for name, prediction in scores.items():
        metrics[name] = evaluate(rows, prediction)
        metrics[name]["delta_vs_baseline"] = delta_interval(rows, prediction, scores["baseline"])
        metrics[name]["top_10_pct"] = review[name][REFERENCE_BUDGET]
        metrics[name]["reply_rate"] = intervals.reply_rate[0]
        metrics[name]["intervals"] = {key: [lo, hi] for key, (_, lo, hi) in intervals.at(prediction).items()}
        metrics[name]["intervals"]["reply_rate"] = list(intervals.reply_rate[1:])
    return metrics


def run(data: Path, out: Path, threads: int) -> None:
    features = build_features(data)
    keys = features.keys
    train_rows = keys.index[keys["split"].eq("train")]
    train = (keys.loc[train_rows].rename_axis("row").reset_index()
             .sort_values("campaign", kind="stable").reset_index(drop=True))
    val = keys[keys["split"].eq("val")]
    augmented = pd.concat([features.tabular, features.text_stats], axis=1)
    with_matches = pd.concat([augmented, features.word_matches], axis=1)
    semantic = semantic_matches(features.documents, data / ".feature-cache", threads)
    with_semantic = pd.concat([with_matches, semantic], axis=1)

    comparisons, weights = sample_comparisons(train)
    print(f"Fitting on {len(train):,} train rows with {len(comparisons):,} sampled comparisons.", flush=True)
    log = TrialLog(out / "trials.csv", val)
    with threadpool_limits(limits=threads):
        variants = {
            "baseline": fit_baseline(features.baseline, keys, train_rows, log),
            "followers": fit_followers(features.baseline, log),
        }
        catboost_features = {
            "ranker_tabular": features.tabular, "ranker_text": augmented, "ranker_overlap": with_matches,
            "classifier_text": augmented, "ranker_semantic": with_semantic,
        }
        for name, frame in catboost_features.items():
            variants[name] = search_catboost(
                name, frame, train, comparisons, weights, log, threads, classifier=name == "classifier_text",
            )
        variants["sparse_text"] = search_sparse_text(features.documents, train["row"], comparisons, weights, log)
        variants["baseline_sparse"] = fit_blend("baseline_sparse", BLENDS["baseline_sparse"], "baseline", variants, keys, log)
        variants["ensemble"] = fit_blend("ensemble", BLENDS["ensemble"], "ranker_text", variants, keys, log)

        val_scores = {name: variant.validation for name, variant in variants.items()}
        val_review = {name: review_curve(val, scores, REVIEW_BUDGETS) for name, scores in val_scores.items()}
        budget_choices = {name: choose_budgets(curve) for name, curve in val_review.items()}
        val_metrics = evaluate_models(val, val_scores, val_review)
        selected = max(val_metrics, key=lambda name: val_metrics[name]["auc"])
        print(f"Selected on val: {selected} ({val_metrics[selected]['auc']:.4f}).", flush=True)

        test = keys[keys["split"].eq("test")]
        test_scores = {name: variant.predict(test.index) for name, variant in variants.items()}

    test_review = {
        name: review_curve(test, scores, {REFERENCE_BUDGET, *budget_choices[name].values()})
        for name, scores in test_scores.items()
    }
    test_metrics = evaluate_models(test, test_scores, test_review)
    budget_rows = []
    for name, curve in val_review.items():
        budget_rows.extend({"model": name, "split": "val", "policy": "grid", **row} for row in curve.values())
        for policy, budget in budget_choices[name].items():
            budget_rows.append({"model": name, "split": "val", "policy": policy, **curve[budget]})
            budget_rows.append({"model": name, "split": "test", "policy": policy, **test_review[name][budget]})
    metrics = {
        "selected": selected,
        "validation": val_metrics,
        "pairlogit_vs_logloss": {
            "val": delta_interval(val, val_scores["ranker_text"], val_scores["classifier_text"]),
            "test": delta_interval(test, test_scores["ranker_text"], test_scores["classifier_text"]),
        },
        "test": {
            "models": test_metrics,
            "baseline": test_metrics["baseline"],
            "selected": test_metrics[selected],
            "delta": test_metrics[selected]["delta_vs_baseline"],
        },
        "data_counts": {
            name: {"people": int(part["person"].nunique()), "pairs": len(part), "replies": int(part["label"].sum())}
            for name, part in keys.groupby("split")
        },
        "budget_analysis": budget_rows,
        "configurations": {name: {"trial": variant.trial, "iteration": variant.step, "unit": variant.unit,
                                  "round": variant.round_number, "fit_budget": variant.budget}
                           for name, variant in variants.items()},
        "versions": {name: version(name) for name in
                     ("catboost", "numpy", "pandas", "scikit-learn", "scipy", "torch", "transformers", "matplotlib")},
    }
    predictions = out / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    for name in val_scores:
        pd.concat([
            val[["pair"]].assign(score=val_scores[name]),
            test[["pair"]].assign(score=test_scores[name]),
        ]).to_csv(predictions / f"{name}.csv", index=False)
    copyfile(predictions / f"{selected}.csv", predictions / "solution.csv")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    write_learning_curves(out, val, list(variants.values()))
    write_summary(out, metrics)
    print(f"Test within-campaign AUC: {test_metrics[selected]['auc']:.4f} "
          f"(baseline {test_metrics['baseline']['auc']:.4f}).")
    print(f"All model metrics: {out / 'metrics.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="directory with the extracted tables and text")
    parser.add_argument("--output", type=Path, default=OUT, help="directory for predictions and metrics")
    parser.add_argument("--threads", type=int, default=4, help="number of CPU threads")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least one")
    run(args.data, args.output, args.threads)


if __name__ == "__main__":
    main()
