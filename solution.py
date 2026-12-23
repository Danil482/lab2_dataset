"""Rank Kairos Outreach pairs using tabular features and text from the release"""

from __future__ import annotations

import argparse
import json
import re
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from baseline import SETTINGS
from kairos_outreach.data import DATA_DIR, load_pairs, load_profile
from kairos_outreach.features import build
from kairos_outreach.metric import within_campaign_auc

TEXT_FIELDS = ("lead", "profile", "posts", "message")
RECIPIENT_FIELDS = TEXT_FIELDS[:-1]
BLEND_WEIGHTS = (0.0, 0.25, 0.50)
PSEUDONYMS = re.compile(r"⟨[^⟨⟩]+⟩|https?://\S+|\b(?:AUTHOR|CAMPAIGN|PAIR)_\d+\b", re.I)


def clean_text(*parts: str | None) -> str:
    text = " ".join(part for part in parts if part)
    return " ".join(PSEUDONYMS.sub(" ", text).split())


def profile_text(person: str, data: Path) -> tuple[str, str, int]:
    profile = load_profile(person, data)
    bio = clean_text(profile.get("headline"), profile.get("summary"))

    path = data / "posts" / f"{person}.json"
    feed = json.loads(path.read_text(encoding="utf-8"))
    own_posts = []
    for post in feed["posts"]:
        author = post.get("author")
        if isinstance(author, dict) and author.get("code") == person and post.get("text"):
            own_posts.append(post)
    own_posts.sort(key=lambda post: post.get("postedDateTimestamp") or 0, reverse=True)
    posts = " ".join(clean_text(post["text"])[:800] for post in own_posts[:8])
    return bio, posts, len(feed["posts"])


def text_columns(pairs: pd.DataFrame, data: Path) -> pd.DataFrame:
    profiles = {
        person: profile_text(person, data)
        for person in pairs.loc[pairs["has_profile"].eq(1), "person"].unique()
    }
    messages = {}
    wanted = set(pairs["pair"])
    with (data / "sequences.jsonl").open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            sequence = json.loads(line)
            if sequence["pair"] in wanted:
                messages[sequence["pair"]] = clean_text(
                    *(step.get(field) for step in sequence["steps"] for field in ("subject", "text"))
                )

    rows = []
    for row in pairs.itertuples(index=False):
        bio, posts, post_count = profiles.get(row.person, ("", "", np.nan))
        lead = clean_text(row.lead_title, row.lead_industry, row.lead_country)
        rows.append((lead, bio, posts, messages[row.pair], post_count))
    return pd.DataFrame(rows, index=pairs.index, columns=[*TEXT_FIELDS, "n_posts_with_reposts"])


def text_vectors(docs: pd.DataFrame, vectorizer: TfidfVectorizer) -> dict[str, csr_matrix]:
    vectors = {}
    for field in TEXT_FIELDS:
        # A person's profile and a campaign's message are repeated across many pairs
        texts = pd.Index(docs[field].drop_duplicates())
        vectors[field] = vectorizer.transform(texts)[texts.get_indexer(docs[field])]
    return vectors


def numeric_inputs(table: pd.DataFrame, docs: pd.DataFrame, vectors: dict[str, csr_matrix]) -> pd.DataFrame:
    message = vectors["message"]
    has_message = message.getnnz(axis=1) > 0
    similarities = {}
    for field in RECIPIENT_FIELDS:
        recipient = vectors[field]
        cosine = np.asarray(message.multiply(recipient).sum(axis=1)).ravel()
        cosine[~has_message | (recipient.getnnz(axis=1) == 0)] = np.nan
        similarities[f"message_{field}_cosine"] = cosine

    numeric = table.drop(columns=["pair", "person", "campaign", "split", "label"])
    # The baseline count is missing for feeds that contain only reposts
    numeric["n_posts_with_reposts"] = docs["n_posts_with_reposts"]
    numeric = numeric.join(pd.DataFrame(similarities, index=table.index))
    return numeric


def model_inputs(
    table: pd.DataFrame, docs: pd.DataFrame, vectorizer: TfidfVectorizer
) -> tuple[pd.DataFrame, csr_matrix]:
    vectors = text_vectors(docs, vectorizer)
    numeric = numeric_inputs(table, docs, vectors)
    lexical = hstack([vectors[field] for field in RECIPIENT_FIELDS], format="csr")
    return numeric, lexical


def campaign_ranks(score: np.ndarray, campaign: pd.Series) -> np.ndarray:
    return pd.Series(score, index=campaign.index).groupby(campaign).rank(pct=True).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="Unpacked Kairos Outreach release")
    parser.add_argument("--split", choices=("val", "test"), default="val", help="Which split to export")
    parser.add_argument("--output", type=Path, help="Prediction CSV path")
    args = parser.parse_args()

    table = build(args.data)
    pairs = load_pairs(args.data).set_index("pair").loc[table["pair"]].reset_index()
    pairs["has_profile"] = table["has_profile"]
    train_mask = table["split"].eq("train")
    val_mask = table["split"].eq("val")
    train, val = table.loc[train_mask], table.loc[val_mask]
    docs = text_columns(pairs.loc[train_mask | val_mask], args.data)
    train_docs, val_docs = docs.loc[train.index], docs.loc[val.index]

    # A shared vocabulary makes cosine scores comparable across text sources
    corpus = dict.fromkeys(chain.from_iterable(train_docs[field] for field in TEXT_FIELDS))
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=40_000,
                                 sublinear_tf=True, dtype=np.float64)
    vectorizer.fit(corpus)

    numeric, lexical = model_inputs(train, train_docs, vectorizer)
    boosted = HistGradientBoostingClassifier(**SETTINGS).fit(numeric, train["label"])
    linear = LogisticRegression(max_iter=500).fit(lexical, train["label"])

    def predict(rows: pd.DataFrame, docs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        tab, text = model_inputs(rows, docs, vectorizer)
        return (campaign_ranks(boosted.predict_proba(tab)[:, 1], rows["campaign"]),
                campaign_ranks(linear.decision_function(text), rows["campaign"]))

    val_boosted, val_linear = predict(val, val_docs)
    val_auc = {}
    for weight in BLEND_WEIGHTS:
        score = (1 - weight) * val_boosted + weight * val_linear
        val_auc[weight] = within_campaign_auc(val["label"], score, val["campaign"])
        print(f"val, lexical weight {weight:.2f}: {val_auc[weight]:.4f}")
    weight = max(BLEND_WEIGHTS, key=val_auc.__getitem__)
    print(f"Selected lexical weight: {weight:.2f}")

    if args.split == "test":
        test_mask = table["split"].eq("test")
        rows = table.loc[test_mask]
        tree_rank, text_rank = predict(rows, text_columns(pairs.loc[test_mask], args.data))
    else:
        rows, tree_rank, text_rank = val, val_boosted, val_linear

    predictions = rows[["pair"]].assign(score=(1 - weight) * tree_rank + weight * text_rank)
    default_dir = Path(__file__).resolve().parent / "results" / "predictions"
    output = args.output or default_dir / f"solution_{args.split}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output, index=False)
    print(f"Wrote {len(predictions):,} predictions to {output}")


if __name__ == "__main__":
    main()
