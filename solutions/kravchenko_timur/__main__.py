import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from kairos_outreach.data import DATA_DIR, load_pairs

from .features import recipients
from .media import media_features
from .model import predict


def main():
    parser = argparse.ArgumentParser(description="Rank outreach recipients within each campaign.")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    cache = Path("results/kravchenko_timur")
    pairs = load_pairs(args.data)
    pairs = pairs.loc[pairs.split.isin(["train", args.split])]
    y = pairs.loc[pairs.split == "train", "label"].to_numpy()
    print("Reading profiles and posts", flush=True)
    frame, own_posts = recipients(args.data, pairs.drop(columns="label"))
    train = frame.loc[frame.split == "train"]
    score = frame.loc[frame.split == args.split]
    if score.empty or not score.pair.is_unique or set(train.person).intersection(score.person):
        raise ValueError("Invalid prediction split")

    with threadpool_limits(1, user_api="blas"), threadpool_limits(args.threads, user_api="openmp"):
        media = media_features(args.data, train, score, own_posts, cache, args.threads)
        print("Fitting ranking models", flush=True)
        values = predict(train, score, y, media, args.threads)
    if values.shape != (len(score),) or not np.isfinite(values).all():
        raise ValueError("Invalid predictions")
    path = cache / f"{args.split}.csv"
    score[["pair"]].assign(score=values).to_csv(path, index=False)
    print(f"Wrote {len(score):,} predictions to {path}")


if __name__ == "__main__":
    main()
