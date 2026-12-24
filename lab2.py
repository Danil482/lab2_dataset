"""lab2. Reproduce the personalized ranking model on the official person split."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from solution.contacts import make_inputs
from solution.profiles import read_profiles
from solution.relative import relative_features
from solution.messages import personalized_features
from solution.model import base_features, extended, fit


def run(root, model_dir, output):
    data = make_inputs(root)
    keys = data.keys
    train = np.flatnonzero(keys.split == "train")
    held = np.flatnonzero(keys.split != "train")
    y = keys.label.to_numpy()[train]
    campaigns = keys.campaign.to_numpy()[train]
    if set(y) != {0, 1} or not keys.label.iloc[held].eq(-1).all():
        raise ValueError("Expected training labels and masked validation/test labels")

    print("Reading professional profiles", flush=True)
    profiles, docs, measures = read_profiles(root, data)
    print("Fitting peer comparisons on train", flush=True)
    with threadpool_limits(limits=2):
        base = base_features(data, profiles, train)
        relative = relative_features(data, profiles, docs, measures, train)
    personal = personalized_features(data, docs, relative, train, model_dir)
    # Shrink the new features so that L2 regularization limits their influence.
    extra = np.column_stack([relative, 0.25 * personal.to_numpy()])
    if not np.isfinite(extra).all():
        raise ValueError("Missing or non-finite features")

    print("Training the campaign ranker", flush=True)
    with threadpool_limits(limits=2):
        weights = fit(extended(base[train], extra[train]), y, campaigns)
        scores = extended(base[held], extra[held]) @ weights

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite predictions")
    predictions = keys.iloc[held][["pair"]].assign(score=scores.round(12))
    output.parent.mkdir(exist_ok=True, parents=True)
    predictions.to_csv(output, index=False)
    print(f"Saved {len(predictions):,} validation and test scores to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=Path("results/minilm"))
    parser.add_argument("--output", type=Path, default=Path("results/lab2.csv"))
    args = parser.parse_args()
    run(args.data, args.model, args.output)
