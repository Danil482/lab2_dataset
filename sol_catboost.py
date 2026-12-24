"""Train a CPU CatBoostRanker on Kairos Outreach and write pair,score for val and test."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.feature_extraction.text import TfidfVectorizer

from kairos_outreach.features import build
from kairos_outreach.metric import within_campaign_auc_ci


ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "results" / "predictions"
KEYS = ["pair", "person", "campaign", "split", "label"]
CATEGORIES = ["lead_title", "lead_industry"]
TREE_COUNTS = (150, 300, 500)
SEED = 42


def first_message(steps):
    if not isinstance(steps, list) or not steps:
        return ""
    first = steps[0]
    return " ".join(str(first.get(field) or "") for field in ("subject", "text"))


def text_match(vectorizer, recipient, message, train):
    try:
        vectorizer.fit(pd.concat([recipient[train], message[train]]))
    except ValueError as exc:
        if "empty vocabulary" in str(exc):
            return np.zeros(len(recipient), dtype=np.float32)
        raise
    result = np.empty(len(recipient), dtype=np.float32)
    for start in range(0, len(result), 512):
        batch = slice(start, start + 512)
        left = vectorizer.transform(recipient.iloc[batch])
        right = vectorizer.transform(message.iloc[batch])
        result[batch] = np.asarray(left.multiply(right).sum(axis=1)).ravel()
    return result


def load_features(data_dir):
    table = build(data_dir).reset_index(drop=True)
    if table["pair"].isna().any() or table["pair"].duplicated().any():
        raise ValueError("Expected one baseline row per pair.")
    if table["campaign"].isna().any():
        raise ValueError("Every pair needs a campaign.")

    baseline = table.drop(columns=KEYS).drop(columns=CATEGORIES, errors="ignore")
    features = baseline.astype(np.float32).replace([np.inf, -np.inf], np.nan)
    leads = pd.read_csv(data_dir / "pairs.csv", usecols=["pair", *CATEGORIES]).set_index("pair")
    leads = leads.reindex(table["pair"]).reset_index(drop=True)
    recipient = leads["lead_title"].fillna("") + " " + leads["lead_industry"].fillna("")
    for column in CATEGORIES:
        cleaned = leads[column].fillna("").astype(str).str.strip().str.casefold()
        features[column] = cleaned.replace("", "__missing__").astype(object)

    sequences = pd.read_json(data_dir / "sequences.jsonl", lines=True).set_index("pair")
    message = table["pair"].map(sequences["steps"].map(first_message)).fillna("")
    train = table["split"].eq("train")
    features["text_match"] = text_match(
        TfidfVectorizer(max_features=20_000), recipient, message, train,
    )
    features["text_match_chars"] = text_match(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20_000),
        recipient, message, train,
    )
    return table[KEYS], features


def training_pool(train, features, threads, pair_cap=20_000):
    train = train.sort_values("campaign", kind="stable")
    labels = train["label"].to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Training labels must be binary.")
    rng = np.random.default_rng(SEED)
    pairs, weights = [], []
    for positions in train.groupby("campaign", sort=False).indices.values():
        winners = positions[labels[positions] == 1]
        others = positions[labels[positions] == 0]
        possible = len(winners) * len(others)
        if possible == 0:
            continue
        count = min(possible, pair_cap)
        indices = np.arange(possible) if count == possible else rng.choice(possible, count, replace=False)
        winner_indices, other_indices = np.divmod(indices, len(others))
        pairs.append(np.column_stack([winners[winner_indices], others[other_indices]]))
        weights.append(np.full(count, possible / count))
    if not pairs:
        raise ValueError("No training campaign contains both a reply and a non-reply.")
    return Pool(
        features.loc[train.index], label=labels.astype(int), cat_features=CATEGORIES,
        group_id=train["campaign"].astype(str).to_numpy(), pairs=np.concatenate(pairs),
        pairs_weight=np.concatenate(weights), thread_count=threads,
    )


def validation_auc(val, scores):
    auc, _, _, _ = within_campaign_auc_ci(val["label"], scores, val["campaign"])
    if not np.isfinite(auc):
        raise ValueError("Validation AUC is undefined. Check the split and campaign labels.")
    return auc


def reference_auc(path, val):
    saved = pd.read_csv(
        path, usecols=["pair", "score"], dtype={"pair": str, "score": float},
        float_precision="round_trip",
    ).set_index("pair", verify_integrity=True)
    scores = saved["score"].reindex(val["pair"].astype(str)).to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError(f"{path} needs a finite score for every validation pair.")
    return validation_auc(val, scores)


def run(data_dir, reference, output, threads):
    rows, features = load_features(data_dir)
    train = rows.loc[rows["split"].eq("train")]
    val = rows.loc[rows["split"].eq("val")]
    if train.empty or val.empty or not rows["split"].eq("test").any():
        raise ValueError("Expected train, val and test rows in the course release.")
    reference_score = None
    if reference is not None:
        reference_score = reference_auc(reference, val)
        print(f"{reference.name}: val AUC {reference_score:.6f}", flush=True)

    ranker = CatBoostRanker(
        loss_function="PairLogit", iterations=max(TREE_COUNTS), depth=5, learning_rate=0.04,
        l2_leaf_reg=6, random_seed=SEED, task_type="CPU", thread_count=threads,
        verbose=False, allow_writing_files=False,
    )
    ranker.fit(training_pool(train, features, threads))
    val_pool = Pool(features.loc[val.index], cat_features=CATEGORIES, thread_count=threads)
    best_auc, best_count = -np.inf, None
    for count in TREE_COUNTS:
        scores = ranker.predict(val_pool, ntree_end=count, thread_count=threads)
        auc = validation_auc(val, scores)
        print(f"CatBoost {count:3d} trees: val AUC {auc:.6f}")
        if auc > best_auc:
            best_auc, best_count = auc, count
    print(f"Selected CatBoost: {best_count} trees, val AUC {best_auc:.6f}")
    if reference_score is not None:
        print(f"CatBoost minus {reference.name} on val: {best_auc - reference_score:+.6f}")

    heldout = rows.loc[rows["split"].isin(["val", "test"]), ["pair"]].copy()
    pool = Pool(features.loc[heldout.index], cat_features=CATEGORIES, thread_count=threads)
    heldout["score"] = ranker.predict(pool, ntree_end=best_count, thread_count=threads)
    if not np.isfinite(heldout["score"]).all():
        raise ValueError("CatBoost returned a non-finite score.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=output.parent, delete=False, newline="") as tmp:
        temp_path = Path(tmp.name)
    try:
        heldout.to_csv(temp_path, index=False)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Written {output} ({len(heldout):,} pairs)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--reference", type=Path, help="Compare on val (default: sol_history.csv if present)")
    parser.add_argument("--out", type=Path, default=PREDICTIONS / "sol_catboost.csv")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads, default 4")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    reference = args.reference
    if reference is None and (PREDICTIONS / "sol_history.csv").is_file():
        reference = PREDICTIONS / "sol_history.csv"
    if reference is not None:
        if not reference.is_file():
            parser.error(f"Missing reference CSV: {reference}")
        if reference.resolve() == args.out.resolve():
            parser.error("--out and --reference must be different files")
    run(args.data, reference, args.out, args.threads)


if __name__ == "__main__":
    main()
