"""Train one fixed model and write predictions without evaluating the held-out labels."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .model import predict
from .profiling import (
    activity,
    cohorts,
    documents,
    engagement,
    features,
    neighbors,
    peer,
    quality,
    rhythm,
)
from .profiling.common import guard, sha, write_json


def mask(data, directory):
    """Expose the release through a temporary directory with only train labels."""
    data = data.resolve()
    for name in ("authors", "posts", "campaigns", "sequences.jsonl", "people.csv"):
        (directory / name).symlink_to(data / name, target_is_directory=(data / name).is_dir())
    with (
        (data / "pairs.csv").open(encoding="utf-8-sig", newline="") as src,
        (directory / "pairs.csv").open("x", encoding="utf-8", newline="") as dst,
    ):
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if row["split"] != "train":
                row["label"] = ""
            writer.writerow(row)


def read_split(root):
    pairs = pd.read_csv(
        root / "pairs.csv",
        usecols=["pair", "person", "campaign", "split", "label", "lead_title"],
        keep_default_na=False,
    ).set_index("pair", verify_integrity=True)
    if (
        set(pairs.split) != {"train", "val", "test"}
        or pairs.groupby("person").split.nunique().max() != 1
        or pairs.duplicated(["person", "campaign"]).any()
    ):
        raise ValueError("Expected a disjoint split by recipient and unique person-campaign pairs")
    train = pairs.split.eq("train")
    if not pairs.loc[~train, "label"].eq("").all():
        raise ValueError("Expected masked holdout labels")
    fit = pairs.loc[train, ["person", "campaign", "label"]].copy()
    fit["label"] = fit.label.astype(int)
    return fit, pairs.drop(columns="label")


def build(root, graph):
    table = engagement.add_fields(root, activity.augment(root, features.build(root)))
    if graph:
        table = rhythm.augment(root, table).join(quality.build(root, table), validate="1:1")
    return table


def run(data, work, model, split, out, check_reference=False):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    guard(out)
    parts = ("val", "test") if split == "both" else (split,)
    if any((out / f"{part}.csv").exists() for part in parts):
        raise FileExistsError("Use a fresh output directory for each run")
    graph = model == "graph"
    reference = (
        json.loads(Path(__file__).with_name("reference.json").read_text())[model]
        if check_reference
        else {}
    )
    hashes = {}
    with TemporaryDirectory(dir=out) as folder:
        root = Path(folder)
        mask(data, root)
        fit, rows = read_split(root)
        table = build(root, graph)
        if not table.index.equals(rows.index):
            raise ValueError("Feature alignment error")
        titles = rows.lead_title.map(documents._clean)
        skills = peer.build(root, table, rows.person)
        texts = cohorts.templates(root)
        vectors = neighbors.read_vectors(work, rows.index)

        for part in parts:
            guard(out)
            query = rows.loc[rows.split == part, ["person", "campaign"]]
            scores = predict(table, fit, query, titles, skills, texts, vectors, graph=graph)
            if not np.isfinite(scores).all() or not query.index.equals(scores.index):
                raise ValueError("Incomplete prediction")
            path = out / f"{part}.csv"
            scores.rename("score").rename_axis("pair").to_csv(path, float_format="%.17g", mode="x")
            hashes[part] = sha(path)
            print(model, part, len(scores), hashes[part], flush=True)
            if check_reference and hashes[part] != reference[part]["sha256"]:
                raise ValueError(
                    "Prediction differs from reference. Check the encoding and package versions."
                )
    write_json(out / f"{split}-hashes.json", {"model": model, "sha256": hashes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("results/work"))
    parser.add_argument(
        "--model",
        choices=["pair", "graph"],
        required=True,
        help="graph uses other campaign memberships, which may be later contacts",
    )
    parser.add_argument("--split", choices=["val", "test", "both"], default="val")
    parser.add_argument("--out", type=Path, help="Defaults to results/<model>")
    parser.add_argument(
        "--check-reference", action="store_true", help="Require byte-identical CSV files"
    )
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("results") / args.model
    run(**vars(args))


if __name__ == "__main__":
    main()
