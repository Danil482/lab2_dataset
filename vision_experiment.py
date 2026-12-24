"""Compare a fixed text CatBoost ranker with and without visual features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from conclusions_analysis import selected_tree_settings
from kairos_outreach.data import DATA_DIR
from kairos_outreach.metric import campaign_counts, within_campaign_auc
from model_search import SEED, catboost_training_pool, tree_predictor
from outreach_features import build_features
from solution import OUT, delta_interval, sample_comparisons
from vision_features import person_image_vectors


DIMENSIONS = (16, 32)
TEXT = "text_only"
PRESENCE = "text_plus_image_presence"


def project_images(keys: pd.DataFrame, people: pd.DataFrame) -> pd.DataFrame:
    # Fit on unique train people so frequent recipients have no extra weight in PCA.
    train_people = people.index.intersection(keys.loc[keys["split"].eq("train"), "person"].unique())
    pca = PCA(n_components=max(DIMENSIONS), svd_solver="full").fit(people.loc[train_people])
    coordinates = pd.DataFrame(pca.transform(people), index=people.index,
                               columns=[f"dinov2_pc_{i + 1}" for i in range(max(DIMENSIONS))])
    mapped = coordinates.reindex(keys["person"])
    mapped.index = keys.index
    return mapped


def score_comparisons(rows: pd.DataFrame, scores: dict[str, np.ndarray], image_model: str) -> dict:
    counts = campaign_counts(rows["label"], scores[TEXT], rows["campaign"])
    if counts.empty:
        raise ValueError("The evaluation subset has no campaign with both a reply and a non-reply.")
    return {
        "rows": len(rows), "replies": int(rows["label"].sum()), "comparable_campaigns": len(counts),
        "auc": {name: within_campaign_auc(rows["label"], preds, rows["campaign"]) for name, preds in scores.items()},
        "delta_vs_text": {name: delta_interval(rows, preds, scores[TEXT]) for name, preds in scores.items() if name != TEXT},
        "visual_delta_vs_presence": delta_interval(rows, scores[image_model], scores[PRESENCE]),
    }


def run(data: Path, results: Path, threads: int, device: str) -> None:
    people, encoding = person_image_vectors(data, threads, device)
    features = build_features(data)
    keys = features.keys
    train = (keys.loc[keys["split"].eq("train")].rename_axis("row").reset_index()
             .sort_values("campaign", kind="stable").reset_index(drop=True))
    val = keys.loc[keys["split"].eq("val")]
    has_image = keys["person"].isin(people.index)
    text = pd.concat([features.tabular, features.text_stats], axis=1)
    with_presence = text.assign(has_post_image=has_image.astype(np.int8))
    setting, = selected_tree_settings(results, ("ranker_text",))
    tree_params = {name: value for name, value in setting.items() if name != "source"}
    checkpoints = tree_params["iterations"]
    comparisons, weights = sample_comparisons(train)

    with threadpool_limits(limits=threads):
        coordinates = project_images(keys, people)
        frames = {TEXT: text, PRESENCE: with_presence}
        for n in DIMENSIONS:
            frames[f"dinov2_{n}"] = pd.concat([with_presence, coordinates.iloc[:, :n]], axis=1)
        predictors = {}
        for name, frame in frames.items():
            print(f"Fitting {name} with the saved {checkpoints}-tree text-ranker settings.", flush=True)
            pool = catboost_training_pool(frame, train, comparisons, weights, threads)
            model = CatBoostRanker(loss_function="PairLogit", random_seed=SEED, **tree_params,
                                  verbose=False, allow_writing_files=False, thread_count=threads).fit(pool)
            predictors[name] = tree_predictor(model, frame, threads)

        val_scores = {name: predict(val.index, checkpoints) for name, predict in predictors.items()}
        selected = max((f"dinov2_{n}" for n in DIMENSIONS),
                       key=lambda name: within_campaign_auc(val["label"], val_scores[name], val["campaign"]))
        print(f"Selected {selected} on validation AUC across all recipients.", flush=True)
        test = keys.loc[keys["split"].eq("test")]
        test_scores = {name: predictors[name](test.index, checkpoints) for name in (TEXT, PRESENCE, selected)}

    original = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    original_auc = {"val": original["validation"]["ranker_text"]["auc"],
                    "test": original["test"]["models"]["ranker_text"]["auc"]}
    summary = {"encoding": encoding, "fixed_catboost_settings": tree_params, "selected_visual_model": selected,
               "pca_dimensions_tried": list(DIMENSIONS), "metrics": {}, "coverage": {}}
    csv_rows = []
    for split, rows, scores in (("val", val, val_scores), ("test", test, test_scores)):
        with_images = has_image.loc[rows.index].to_numpy()
        summary["coverage"][split] = {"rows_with_images": int(with_images.sum()), "rows_total": len(rows)}
        metrics = {
            "all": score_comparisons(rows, scores, selected),
            "with_images": score_comparisons(rows.loc[with_images], {k: v[with_images] for k, v in scores.items()}, selected),
        }
        if not np.isclose(metrics["all"]["auc"][TEXT], original_auc[split], atol=1e-12, rtol=0):
            raise ValueError(f"The text-only control did not reproduce the saved {split} AUC.")
        summary["metrics"][split] = metrics
        for scope, values in metrics.items():
            for name, auc in values["auc"].items():
                gap = values["delta_vs_text"].get(name, {"auc_delta": 0.0, "ci95": [0.0, 0.0]})
                low, high = gap["ci95"]
                csv_rows.append({"split": split, "scope": scope, "model": name, "auc": auc,
                                 "delta_vs_text": gap["auc_delta"], "delta_ci95_low": low, "delta_ci95_high": high,
                                 "rows": values["rows"], "replies": values["replies"],
                                 "comparable_campaigns": values["comparable_campaigns"]})
    pd.DataFrame(csv_rows).to_csv(results / "vision_metrics.csv", index=False)
    (results / "vision_experiment.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--results", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least one")
    run(args.data, args.results, args.threads, args.device)


if __name__ == "__main__":
    main()
