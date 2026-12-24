"""Evaluate campaign-relative and audience-overlap features without split leakage."""
from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from kairos_outreach.data import DATA_DIR, load_pairs
from kairos_outreach.features import build
from kairos_outreach.metric import within_campaign_auc_ci
from solution.predict import campaign_pairs


def relative_features(frame: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    numeric = frame.drop(columns=["pair", "person", "campaign", "split", "label"])
    result = {}
    grouped = numeric.groupby([keys["split"], keys["campaign"]], sort=False)
    for column in numeric:
        result[f"{column}_rank"] = grouped[column].rank(pct=True, method="average")
        means = grouped[column].transform("mean")
        stds = grouped[column].transform("std").fillna(0).clip(lower=1e-6)
        result[f"{column}_z"] = ((numeric[column] - means) / stds).clip(-5, 5)
    return pd.DataFrame(result, index=frame.index).astype(float)


def audience_features(pairs: pd.DataFrame) -> pd.DataFrame:
    """Compute split-local, unlabeled campaign audience overlap features."""
    output = np.zeros((len(pairs), 8), dtype=np.float32)
    names = ["person_campaign_degree", "campaign_audience_size", "other_campaigns",
             "overlap_max", "overlap_mean", "overlap_sum", "jaccard_max", "cosine_max"]
    for split_name in ("train", "val", "test"):
        rows = np.flatnonzero(pairs["split"].eq(split_name).to_numpy())
        part = pairs.iloc[rows]
        person_campaigns = part.groupby("person")["campaign"].agg(lambda s: set(s))
        campaign_people = part.groupby("campaign")["person"].agg(lambda s: set(s))
        for row_index in rows:
            row = pairs.iloc[row_index]
            own_campaigns = person_campaigns[row["person"]]
            target_people = campaign_people[row["campaign"]]
            other_campaigns = sorted(own_campaigns - {row["campaign"]})
            overlaps, jaccards, cosines = [], [], []
            for other_campaign in other_campaigns:
                other_people = campaign_people[other_campaign]
                overlap = len(target_people & other_people)
                overlaps.append(overlap)
                union = len(target_people | other_people)
                jaccards.append(overlap / union if union else 0.0)
                denominator = np.sqrt(len(target_people) * len(other_people))
                cosines.append(overlap / denominator if denominator else 0.0)
            values = [len(own_campaigns), len(target_people), len(other_campaigns),
                      max(overlaps, default=0), np.mean(overlaps) if overlaps else 0,
                      sum(overlaps), max(jaccards, default=0), max(cosines, default=0)]
            output[row_index] = values
    return pd.DataFrame(output, columns=names, index=pairs.index)


def pairwise_scores(features: np.ndarray, pairs: pd.DataFrame,
                    train_indices: np.ndarray, eval_indices: np.ndarray) -> np.ndarray:
    pos, neg = campaign_pairs(pairs, train_indices, negatives_per_positive=40)
    differences = features[pos] - features[neg]
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=0.01, max_iter=500, solver="liblinear", random_state=42),
    )
    model.fit(np.vstack([differences, -differences]),
              np.r_[np.ones(len(pos)), np.zeros(len(pos))])
    return model.decision_function(features[eval_indices])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    pairs = load_pairs(args.data).reset_index(drop=True)
    base = build(args.data).reset_index(drop=True)
    columns = [c for c in base if c not in {"pair", "person", "campaign", "split", "label"}]
    train = np.flatnonzero(pairs.split.eq("train"))
    val = np.flatnonzero(pairs.split.eq("val"))
    test = np.flatnonzero(pairs.split.eq("test"))
    train_people = set(pairs.iloc[train]["person"])
    val_people = set(pairs.iloc[val]["person"])
    test_people = set(pairs.iloc[test]["person"])
    if train_people & val_people or train_people & test_people or val_people & test_people:
        raise RuntimeError("the fixed split contains a person overlap")
    y = pairs.label.to_numpy()
    val_rows = pairs.iloc[val]

    relative = relative_features(base, pairs)
    graph = audience_features(pairs)
    feature_sets = {
        "baseline": base[columns],
        "relative": pd.concat([base[columns], relative], axis=1),
        "relative_graph": pd.concat([base[columns], relative, graph], axis=1),
    }
    validation_scores = {}
    for name, table in feature_sets.items():
        settings = (
            dict(max_iter=300, learning_rate=0.03, max_leaf_nodes=15,
                 min_samples_leaf=50, random_state=42)
            if name == "baseline" else
            dict(max_iter=250, learning_rate=0.025, max_leaf_nodes=15,
                 min_samples_leaf=40, l2_regularization=1.0, random_state=42)
        )
        model = HistGradientBoostingClassifier(**settings)
        model.fit(table.iloc[train], y[train])
        score = model.predict_proba(table.iloc[val])[:, 1]
        validation_scores[name] = score
        print(name, within_campaign_auc_ci(val_rows.label, score, val_rows.campaign), flush=True)

        for weighting in (False, True):
            if name == "baseline" and weighting:
                continue
            if weighting:
                train_rows = pairs.iloc[train]
                counts = train_rows.groupby("campaign").label.agg(["size", "sum"])
                weights = np.where(
                    y[train] == 1,
                    train_rows.campaign.map(counts["size"] - counts["sum"]),
                    train_rows.campaign.map(counts["sum"]),
                ).astype(float)
                weighted = HistGradientBoostingClassifier(
                    max_iter=250, learning_rate=0.025, max_leaf_nodes=15,
                    min_samples_leaf=40, l2_regularization=1.0, random_state=42,
                ).fit(table.iloc[train], y[train], sample_weight=weights)
                sw = weighted.predict_proba(table.iloc[val])[:, 1]
                print(name + "_weighted", within_campaign_auc_ci(
                    val_rows.label, sw, val_rows.campaign), flush=True)

    # Grouped out-of-fold comparison keeps every person's rows in one fold.
    grouped = GroupKFold(n_splits=4)
    oof_baseline = np.full(len(train), np.nan)
    oof_relative = np.full(len(train), np.nan)
    oof_graph = np.full(len(train), np.nan)
    train_people = pairs.iloc[train]["person"].to_numpy()
    for fold, (fit_positions, hold_positions) in enumerate(
        grouped.split(train, y[train], groups=train_people), start=1
    ):
        fit_rows = train[fit_positions]
        hold_rows = train[hold_positions]
        for destination, table in (
            (oof_baseline, feature_sets["baseline"]),
            (oof_relative, feature_sets["relative"]),
            (oof_graph, feature_sets["relative_graph"]),
        ):
            settings = (
                dict(max_iter=300, learning_rate=0.03, max_leaf_nodes=15,
                     min_samples_leaf=50, random_state=42)
                if destination is oof_baseline else
                dict(max_iter=250, learning_rate=0.025, max_leaf_nodes=15,
                     min_samples_leaf=40, l2_regularization=1.0, random_state=42)
            )
            model = HistGradientBoostingClassifier(**settings).fit(
                table.iloc[fit_rows], y[fit_rows]
            )
            destination[hold_positions] = model.predict_proba(
                table.iloc[hold_rows]
            )[:, 1]
        print(f"finished person-grouped fold {fold}/4", flush=True)
    train_rows = pairs.iloc[train]
    print("baseline_train_oof", within_campaign_auc_ci(
        train_rows.label, oof_baseline, train_rows.campaign), flush=True)
    print("relative_train_oof", within_campaign_auc_ci(
        train_rows.label, oof_relative, train_rows.campaign), flush=True)
    print("relative_graph_train_oof", within_campaign_auc_ci(
        train_rows.label, oof_graph, train_rows.campaign), flush=True)

    def campaign_ranks(indices: np.ndarray, scores: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame({
            "campaign": pairs.iloc[indices]["campaign"].to_numpy(),
            "score": scores,
        })
        return frame.groupby("campaign")["score"].rank(pct=True, method="average").to_numpy()

    val_ranks = {
        name: campaign_ranks(val, validation_scores[name])
        for name in ("baseline", "relative", "relative_graph")
    }
    candidates = [("baseline", 1.0, 0.0, 0.0),
                  ("relative", 0.0, 1.0, 0.0),
                  ("relative_graph", 0.0, 0.0, 1.0)]
    for baseline_pct in range(21):
        for relative_pct in range(21 - baseline_pct):
            graph_pct = 20 - baseline_pct - relative_pct
            candidates.append((
                "blend", baseline_pct / 20, relative_pct / 20, graph_pct / 20
            ))
    selected = max(
        candidates,
        key=lambda item: within_campaign_auc_ci(
            val_rows.label,
            item[1] * val_ranks["baseline"] + item[2] * val_ranks["relative"]
            + item[3] * val_ranks["relative_graph"],
            val_rows.campaign,
        )[0],
    )
    _, baseline_weight, relative_weight, graph_weight = selected
    selected_val = (baseline_weight * val_ranks["baseline"]
                    + relative_weight * val_ranks["relative"]
                    + graph_weight * val_ranks["relative_graph"])
    print("selected_validation_weights", {
        "baseline": baseline_weight, "relative": relative_weight,
        "relative_graph": graph_weight,
    }, flush=True)
    print("selected_blend_validation", within_campaign_auc_ci(
        val_rows.label, selected_val, val_rows.campaign), flush=True)
    train_rows = pairs.iloc[train]
    train_ranks = {}
    for name, scores in (("baseline", oof_baseline), ("relative", oof_relative),
                         ("relative_graph", oof_graph)):
        rank_frame = pd.DataFrame({"campaign": train_rows.campaign.to_numpy(),
                                   "score": scores})
        train_ranks[name] = rank_frame.groupby("campaign")["score"].rank(
            pct=True, method="average"
        ).to_numpy()
    selected_oof = (baseline_weight * train_ranks["baseline"]
                    + relative_weight * train_ranks["relative"]
                    + graph_weight * train_ranks["relative_graph"])
    print("selected_blend_train_oof", within_campaign_auc_ci(
        train_rows.label, selected_oof, train_rows.campaign), flush=True)

    test_rows = pairs.iloc[test]
    test_scores = {}
    for name in ("baseline", "relative", "relative_graph"):
        table = feature_sets[name]
        settings = (
            dict(max_iter=300, learning_rate=0.03, max_leaf_nodes=15,
                 min_samples_leaf=50, random_state=42)
            if name == "baseline" else
            dict(max_iter=250, learning_rate=0.025, max_leaf_nodes=15,
                 min_samples_leaf=40, l2_regularization=1.0, random_state=42)
        )
        model = HistGradientBoostingClassifier(**settings).fit(table.iloc[train], y[train])
        eval_rows = np.r_[val, test]
        scores = model.predict_proba(table.iloc[eval_rows])[:, 1]
        scores_by_row = dict(zip(eval_rows, scores))
        test_scores[name] = np.asarray([scores_by_row[index] for index in test])

    test_ranks = {
        name: campaign_ranks(test, test_scores[name])
        for name in ("baseline", "relative", "relative_graph")
    }
    blend_test = (baseline_weight * test_ranks["baseline"]
                  + relative_weight * test_ranks["relative"]
                  + graph_weight * test_ranks["relative_graph"])
    output = Path("results/predictions")
    output.mkdir(parents=True, exist_ok=True)
    for name, scores in (("baseline", test_scores["baseline"]),
                         ("relative", test_scores["relative"]),
                         ("relative_graph", test_scores["relative_graph"]),
                         ("blend", blend_test)):
        pd.DataFrame({"pair": test_rows.pair, "score": scores}).to_csv(
            output / f"advanced_{name}_test.csv", index=False
        )
    for name, scores in val_ranks.items():
        pd.DataFrame({"pair": val_rows.pair, "score": scores}).to_csv(
            output / f"advanced_{name}_val.csv", index=False
        )
    pd.DataFrame({"pair": val_rows.pair, "score": selected_val}).to_csv(
        output / "advanced_numeric_blend_val.csv", index=False
    )
    pd.DataFrame({"pair": val_rows.pair, "score": selected_val}).to_csv(
        output / "advanced_blend_val.csv", index=False
    )


if __name__ == "__main__":
    main()
