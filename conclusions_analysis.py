"""Run the campaign breakdown and matched CatBoost comparison for the report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker
from threadpoolctl import threadpool_limits

from kairos_outreach.data import DATA_DIR, load_pairs
from kairos_outreach.metric import campaign_counts, within_campaign_auc
from model_search import SEED, catboost_training_pool, tree_predictor
from outreach_features import build_features
from solution import OUT, delta_interval, sample_comparisons


SHARED_CATBOOST_SETTINGS = {
    "random_seed": SEED,
    "bootstrap_type": "No",
    "boosting_type": "Plain",
    "boost_from_average": False,
    "leaf_estimation_method": "Newton",
    "leaf_estimation_iterations": 1,
}


def campaign_breakdown(rows: pd.DataFrame, predictions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    scored = rows.merge(predictions, on="pair", how="left", validate="one_to_one")
    if not np.isfinite(scored[["baseline", "blend"]]).all().all():
        raise ValueError("Every evaluated pair needs both saved scores.")
    baseline = campaign_counts(scored["label"], scored["baseline"], scored["campaign"])
    blend = campaign_counts(scored["label"], scored["blend"], scored["campaign"])
    detail = baseline.rename(columns={"n": "recipients", "pos": "replies", "twos": "comparisons"}).drop(columns="concordant")
    detail.index.name = "campaign"
    detail["baseline_auc"] = baseline["concordant"] / baseline["twos"]
    detail["blend_auc"] = blend["concordant"] / blend["twos"]
    detail["net_comparisons"] = blend["concordant"] - baseline["concordant"]
    detail["auc_delta"] = detail["net_comparisons"] / detail["comparisons"]
    total = int(detail["comparisons"].sum())
    detail["contribution_to_pooled_auc_delta"] = detail["net_comparisons"] / total
    detail = detail.sort_values("comparisons", ascending=False, kind="stable")
    largest = detail.head(3)
    remaining = detail.iloc[3:]
    largest_positive = detail.loc[detail["net_comparisons"].gt(0), "net_comparisons"].nlargest(3)
    positive_mass = detail["net_comparisons"].clip(lower=0).sum()
    summary = {
        **delta_interval(scored, scored["blend"], scored["baseline"]),
        "improved": int(detail["net_comparisons"].gt(0).sum()),
        "worsened": int(detail["net_comparisons"].lt(0).sum()),
        "tied": int(detail["net_comparisons"].eq(0).sum()),
        "mean_campaign_auc_delta": float(detail["auc_delta"].mean()),
        "comparison_share_top_three_by_size": float(largest["comparisons"].sum() / total),
        "pooled_auc_delta_without_top_three_by_size": (
            float(remaining["net_comparisons"].sum() / remaining["comparisons"].sum()) if len(remaining) else None
        ),
        "positive_gain_share_top_three_by_contribution": (
            float(largest_positive.sum() / positive_mass) if positive_mass else None
        ),
    }
    return detail.reset_index(), summary


def selected_tree_settings(results: Path, models: tuple[str, ...]) -> list[dict]:
    configurations = json.loads((results / "metrics.json").read_text(encoding="utf-8"))["configurations"]
    trials = pd.read_csv(results / "trials.csv", dtype={"trial": str})
    settings = []
    for model in models:
        chosen = configurations[model]
        row = trials.loc[trials["model"].eq(model) & trials["trial"].eq(chosen["trial"])
                         & trials["round"].eq(chosen["round"])]
        if len(row) != 1 or int(row["best_iteration"].item()) != chosen["iteration"]:
            raise ValueError(f"Could not match the saved validation checkpoint for {model}.")
        params = json.loads(row["parameters"].item())
        settings.append({
            "source": model, "depth": params["depth"], "learning_rate": params["learning_rate"],
            "l2_leaf_reg": params["l2_leaf_reg"], "iterations": chosen["iteration"],
        })
    return settings


def compare_objectives(data: Path, settings: list[dict], threads: int) -> list[dict]:
    features = build_features(data)
    frame = pd.concat([features.tabular, features.text_stats], axis=1)
    keys = features.keys
    train = (keys.loc[keys["split"].eq("train")].rename_axis("row").reset_index()
             .sort_values("campaign", kind="stable").reset_index(drop=True))
    comparisons, weights = sample_comparisons(train)
    splits = {name: keys.loc[keys["split"].eq(name)] for name in ("val", "test")}
    estimators = {"PairLogit": CatBoostRanker, "Logloss": CatBoostClassifier}
    pools = {
        objective: catboost_training_pool(frame, train, comparisons, weights, threads, classifier=objective == "Logloss")
        for objective in estimators
    }
    comparisons_by_setting = []
    for setting in settings:
        params = {name: val for name, val in setting.items() if name != "source"}
        count = params["iterations"]
        predictions = {}
        for objective, estimator in estimators.items():
            print(f"Fitting {objective} with depth {params['depth']} and {count} trees.", flush=True)
            model = estimator(loss_function=objective, **params, **SHARED_CATBOOST_SETTINGS, verbose=False,
                              allow_writing_files=False, thread_count=threads).fit(pools[objective])
            actual = model.get_all_params()
            for name, expected in (params | SHARED_CATBOOST_SETTINGS).items():
                value = actual[name]
                matches = np.isclose(value, expected) if isinstance(expected, float) else value == expected
                if not matches:
                    raise ValueError(f"{objective} fitted with {name}={value!r} instead of {expected!r}.")
            if model.tree_count_ != count:
                raise ValueError(f"{objective} used {model.tree_count_} trees instead of {count}.")
            predict = tree_predictor(model, frame, threads)
            predictions[objective] = {split: predict(rows.index, count) for split, rows in splits.items()}
        comparison = {"settings": setting}
        for split, rows in splits.items():
            pairlogit = predictions["PairLogit"][split]
            logloss = predictions["Logloss"][split]
            comparison[split] = {
                "pairlogit_auc": within_campaign_auc(rows["label"], pairlogit, rows["campaign"]),
                "logloss_auc": within_campaign_auc(rows["label"], logloss, rows["campaign"]),
                **delta_interval(rows, pairlogit, logloss),
            }
        comparisons_by_setting.append(comparison)
    return comparisons_by_setting


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--results", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least one")

    rows = load_pairs(args.data)
    stored_scores = pd.read_csv(args.results / "predictions" / "baseline.csv").rename(columns={"score": "baseline"})
    blend_scores = pd.read_csv(args.results / "predictions" / "baseline_sparse.csv").rename(columns={"score": "blend"})
    scores = stored_scores.merge(blend_scores, on="pair", validate="one_to_one")
    tables, summaries = [], {}
    for split in ("val", "test"):
        detail, summaries[split] = campaign_breakdown(rows.loc[rows["split"].eq(split)], scores)
        tables.append(detail.assign(split=split))
    print("Campaign breakdown computed from the saved baseline and blend scores.", flush=True)

    with threadpool_limits(limits=args.threads):
        settings = selected_tree_settings(args.results, ("ranker_text", "classifier_text"))
        matched = compare_objectives(args.data, settings, args.threads)
    pd.concat(tables, ignore_index=True).to_csv(args.results / "campaign_blend.csv", index=False)
    summary = {"blend_by_campaign": summaries, "matched_objectives": matched,
               "shared_catboost_settings": SHARED_CATBOOST_SETTINGS}
    (args.results / "conclusions.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
