"""Train a text ranker on train people and evaluate the fixed validation/test splits."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from kairos_outreach.data import DATA_DIR, load_pairs, load_people, load_profile
from kairos_outreach.features import build
from kairos_outreach.metric import within_campaign_auc_ci

TAG = re.compile(r"⟨[^⟩]+⟩")
BASELINE_SETTINGS = dict(
    max_iter=300,
    learning_rate=0.03,
    max_leaf_nodes=15,
    min_samples_leaf=50,
    random_state=42,
)


def clean(text: str | None) -> str:
    return TAG.sub(" ", text or "").lower()


def profile_document(profile: dict) -> str:
    fields = [profile.get("headline", ""), profile.get("summary", "")]
    for position in profile.get("position", []):
        fields.extend(
            [position.get("title", ""), position.get("companyIndustry", ""),
             position.get("description", "")]
        )
    for education in profile.get("educations", []):
        fields.extend(
            [education.get("degree", ""), education.get("fieldOfStudy", ""),
             education.get("activities", ""), education.get("description", "")]
        )
    fields.extend(skill.get("name", "") for skill in profile.get("skills", []))
    fields.extend(language.get("name", "") for language in profile.get("languages", []))
    return " ".join(clean(value) for value in fields if value)


def load_texts(data_dir: Path, pairs: pd.DataFrame) -> list[str]:
    people = load_people(data_dir).set_index("person")
    profile_docs = {}
    post_docs = {}
    for person, row in people.iterrows():
        if not row["has_profile"]:
            continue
        profile_docs[person] = profile_document(load_profile(person, data_dir))
        post_path = data_dir / "posts" / f"{person}.json"
        feed = json.loads(post_path.read_text(encoding="utf-8"))
        post_docs[person] = " ".join(
            clean((post.get("text") or "") + " " +
                  (post.get("article", {}).get("title") or ""))
            for post in feed["posts"]
            if post.get("text") or post.get("article", {}).get("title")
        )

    user_docs = [
        profile_docs.get(person, "") + " " + post_docs.get(person, "")
        for person in pairs["person"]
    ]
    return user_docs


def campaign_pairs(pairs: pd.DataFrame, train_indices: np.ndarray,
                   seed: int = 42, negatives_per_positive: int = 30
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Return global row indices for within-campaign positive/negative pairs."""
    rng = np.random.default_rng(seed)
    selected = pairs.iloc[train_indices]
    positive_rows = []
    negative_rows = []
    for _, positions in selected.groupby("campaign", sort=True).indices.items():
        global_rows = train_indices[np.asarray(positions, dtype=int)]
        positive = global_rows[pairs.iloc[global_rows]["label"].to_numpy() == 1]
        negative = global_rows[pairs.iloc[global_rows]["label"].to_numpy() == 0]
        for reply_row in positive:
            sampled = rng.choice(negative, size=min(negatives_per_positive, len(negative)),
                                 replace=False)
            positive_rows.extend([reply_row] * len(sampled))
            negative_rows.extend(sampled.tolist())
    return np.asarray(positive_rows), np.asarray(negative_rows)


def train_text_ranker(features, pairs: pd.DataFrame, train_indices: np.ndarray):
    positive_rows, negative_rows = campaign_pairs(pairs, train_indices)
    differences = features[positive_rows] - features[negative_rows]
    pair_features = vstack([differences, -differences], format="csr")
    pair_labels = np.r_[np.ones(len(positive_rows)), np.zeros(len(positive_rows))]
    model = LogisticRegression(C=0.05, max_iter=200, solver="liblinear", random_state=42)
    model.fit(pair_features, pair_labels)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results" / "predictions")
    args = parser.parse_args()

    pairs = load_pairs(args.data).reset_index(drop=True)
    train = np.flatnonzero(pairs["split"].eq("train").to_numpy())
    val = np.flatnonzero(pairs["split"].eq("val").to_numpy())
    test = np.flatnonzero(pairs["split"].eq("test").to_numpy())
    if set(pairs.iloc[train]["person"]) & set(pairs.iloc[val]["person"]):
        raise RuntimeError("train and validation share people")
    if set(pairs.iloc[train]["person"]) & set(pairs.iloc[test]["person"]):
        raise RuntimeError("train and test share people")

    documents = load_texts(args.data, pairs)
    # Fit vocabulary and IDF on train rows only. Validation and test are transform-only.
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_features=60000,
        sublinear_tf=True, strip_accents="unicode", dtype=np.float32,
    )
    vectorizer.fit([documents[index] for index in train])
    text_features = vectorizer.transform(documents)

    text_model = train_text_ranker(text_features, pairs, train)
    text_scores = np.asarray(text_features @ text_model.coef_.T).ravel()

    numeric = build(args.data).reset_index(drop=True)
    columns = [column for column in numeric.columns
               if column not in {"pair", "person", "campaign", "split", "label"}]
    baseline = HistGradientBoostingClassifier(**BASELINE_SETTINGS)
    baseline.fit(numeric.loc[train, columns], pairs.loc[train, "label"])
    baseline_scores = np.full(len(pairs), np.nan)
    baseline_scores[ val ] = baseline.predict_proba(numeric.loc[val, columns])[:, 1]
    baseline_scores[test] = baseline.predict_proba(numeric.loc[test, columns])[:, 1]

    val_rows = pairs.iloc[val]
    weights = (0.0, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
    weight = max(
        weights,
        key=lambda value: within_campaign_auc_ci(
            val_rows["label"], baseline_scores[val] + value * text_scores[val],
            val_rows["campaign"],
        )[0],
    )
    test_rows = pairs.iloc[test]
    outputs = {
        "baseline": (baseline_scores[val], baseline_scores[test]),
        "text": (text_scores[val], text_scores[test]),
        "blend": (baseline_scores[val] + weight * text_scores[val],
                  baseline_scores[test] + weight * text_scores[test]),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (validation_scores, test_scores) in outputs.items():
        for split_name, row_indices, scores in (
            ("val", val, validation_scores), ("test", test, test_scores)
        ):
            split_rows = pairs.iloc[row_indices]
            prediction_path = args.out / f"{name}_{split_name}.csv"
            pd.DataFrame({"pair": split_rows["pair"], "score": scores}).to_csv(
                prediction_path, index=False
            )
            auc, low, high, campaigns = within_campaign_auc_ci(
                split_rows["label"], scores, split_rows["campaign"]
            )
            print(f"{name:8} {split_name:4} AUC {auc:.4f} "
                  f"[{low:.4f}, {high:.4f}] "
                  f"({len(split_rows):,} pairs, {campaigns} campaigns)")
    val_text_auc = within_campaign_auc_ci(
        val_rows["label"], text_scores[val], val_rows["campaign"]
    )
    val_baseline_auc = within_campaign_auc_ci(
        val_rows["label"], baseline_scores[val], val_rows["campaign"]
    )
    val_auc = within_campaign_auc_ci(
        val_rows["label"], baseline_scores[val] + weight * text_scores[val],
        val_rows["campaign"],
    )
    print(f"baseline val AUC {val_baseline_auc[0]:.4f} "
          f"[{val_baseline_auc[1]:.4f}, {val_baseline_auc[2]:.4f}]")
    print(f"text     val AUC {val_text_auc[0]:.4f} "
          f"[{val_text_auc[1]:.4f}, {val_text_auc[2]:.4f}]")
    print(f"selected text weight on validation: {weight:.2f}")
    print(f"blend    val AUC {val_auc[0]:.4f} [{val_auc[1]:.4f}, {val_auc[2]:.4f}]")
    print(f"predictions written to {args.out}")


if __name__ == "__main__":
    main()
