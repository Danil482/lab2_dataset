from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from kairos_outreach.data import DATA_DIR
from kairos_outreach.features import build
from kairos_outreach.metric import within_campaign_auc_ci


OUT = Path(__file__).resolve().parent / "results" / "predictions" / "sol_history.csv"
KEYS = ("pair", "person", "campaign", "split", "label")
SETTINGS = dict(
    max_iter=300, learning_rate=0.03, max_leaf_nodes=15,
    min_samples_leaf=50, random_state=42,
)
RECENT_POSTS = 8
HISTORY_COLUMNS = ["history_text_posts", "history_match", "history_best_post_match"]


def first_message(steps):
    if not isinstance(steps, list) or not steps:
        return ""
    first = steps[0]
    return " ".join(str(first.get(field) or "") for field in ("subject", "text"))


def pair_texts(table, data_dir):
    leads = pd.read_csv(
        data_dir / "pairs.csv", usecols=["pair", "lead_title", "lead_industry"],
    ).set_index("pair")
    lead_text = leads["lead_title"].fillna("") + " " + leads["lead_industry"].fillna("")
    sequences = pd.read_json(data_dir / "sequences.jsonl", lines=True).set_index("pair")
    message_text = sequences["steps"].map(first_message)
    return table["pair"].map(lead_text).fillna(""), table["pair"].map(message_text).fillna("")


def row_cosine(left, right):
    return np.asarray(left.multiply(right).sum(axis=1)).ravel()


def recent_own_posts(data_dir, people):
    """Use only the pre-contact posts from the Lab 2 release."""
    records = []
    for path in sorted((data_dir / "posts").glob("AUTHOR_*.json")):
        if path.stem not in people:
            continue
        with path.open(encoding="utf-8") as file:
            feed = json.load(file)
        owner = feed["author"]
        for post in feed["posts"]:
            author = post.get("author")
            body = post.get("text")
            if isinstance(author, dict) and author.get("code") == owner and isinstance(body, str):
                if body.strip():
                    records.append((owner, post["urn"], post.get("postedDateTimestamp"), body))

    posts = pd.DataFrame(records, columns=["person", "urn", "posted_at", "body"])
    posts["posted_at"] = pd.to_numeric(posts["posted_at"], errors="coerce")
    posts = posts[posts["posted_at"].gt(0)].sort_values("posted_at", ascending=False)
    posts = posts.drop_duplicates(subset=["person", "urn"])
    return posts.groupby("person", sort=False).head(RECENT_POSTS).reset_index(drop=True)


def history_features(table, message, data_dir):
    posts = recent_own_posts(data_dir, set(table["person"]))
    if posts.empty:
        return pd.DataFrame(
            {"history_text_posts": 0.0, "history_match": np.nan,
             "history_best_post_match": np.nan},
            index=table.index,
        )

    by_person = posts.groupby("person", sort=False)["body"]
    history_text = table["person"].map(by_person.agg(" ".join)).fillna("")
    history_count = table["person"].map(by_person.size()).fillna(0)
    train = table["split"].eq("train")
    train_posts = posts["person"].isin(table.loc[train, "person"])
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=30_000)
    vectorizer.fit(pd.concat([message[train], posts.loc[train_posts, "body"]]))

    message_vectors = vectorizer.transform(message)
    has_message = message.str.strip().ne("")
    aggregate_match = row_cosine(message_vectors, vectorizer.transform(history_text))
    aggregate_match[~(history_count.gt(0) & has_message).to_numpy()] = np.nan

    pairs = table[["person"]].reset_index(drop=True).rename_axis("row").reset_index()
    post_rows = posts[["person"]].rename_axis("post_row").reset_index()
    links = pairs.merge(post_rows, on="person", how="inner")
    post_vectors = vectorizer.transform(posts["body"])
    links["match"] = row_cosine(
        message_vectors[links["row"].to_numpy()],
        post_vectors[links["post_row"].to_numpy()],
    )
    best_match = links.groupby("row")["match"].max().reindex(range(len(table))).to_numpy()
    best_match = np.where(has_message.to_numpy(), best_match, np.nan)

    return pd.DataFrame(
        {"history_text_posts": history_count, "history_match": aggregate_match,
         "history_best_post_match": best_match},
        index=table.index,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="Unpacked Lab 2 data directory")
    parser.add_argument("--out", type=Path, default=OUT, help="CSV for the best validation variant")
    args = parser.parse_args()

    table = build(args.data)
    base_columns = [column for column in table if column not in KEYS]
    train = table["split"].eq("train")
    val = table["split"].eq("val")
    recipient, message = pair_texts(table, args.data)
    train_texts = pd.concat([recipient[train], message[train]])

    word_tfidf = TfidfVectorizer(max_features=20_000).fit(train_texts)
    table["text_match"] = row_cosine(
        word_tfidf.transform(recipient), word_tfidf.transform(message),
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=20_000,
    ).fit(train_texts)
    table["text_match_chars"] = row_cosine(
        char_tfidf.transform(recipient), char_tfidf.transform(message),
    )
    table = table.join(history_features(table, message, args.data))

    variants = {
        "text": [],
        "text + chars": ["text_match_chars"],
        "text + history": HISTORY_COLUMNS,
        "text + chars + history": ["text_match_chars", *HISTORY_COLUMNS],
    }
    best_auc = -np.inf
    for name, additions in variants.items():
        columns = [*base_columns, "text_match", *additions]
        model = HistGradientBoostingClassifier(**SETTINGS)
        model.fit(table.loc[train, columns], table.loc[train, "label"])
        scores = model.predict_proba(table.loc[val, columns])[:, 1]
        auc, lo, hi, _ = within_campaign_auc_ci(
            table.loc[val, "label"], scores, table.loc[val, "campaign"],
        )
        print(f"{name:23s} val AUC {auc:.4f} [{lo:.4f}, {hi:.4f}]")
        if auc > best_auc:
            best_auc, best_name, best_model, best_columns = auc, name, model, columns

    predict = table["split"].isin(["val", "test"])
    output = table.loc[predict, ["pair"]].copy()
    output["score"] = best_model.predict_proba(table.loc[predict, best_columns])[:, 1]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False)
    print(f"Selected on val: {best_name} ({best_auc:.4f})")
    print(f"Written {args.out}")


if __name__ == "__main__":
    main()
