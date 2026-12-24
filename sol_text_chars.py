import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from kairos_outreach.data import DATA_DIR
from kairos_outreach.features import build
from kairos_outreach.metric import within_campaign_auc_ci


OUT = Path(__file__).resolve().parent / "results" / "predictions" / "sol_text_chars.csv"


def first_message(steps):
    if not isinstance(steps, list) or not steps:
        return ""
    return " ".join(str(steps[0].get(field) or "") for field in ("subject", "text"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(DATA_DIR))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    table = build(args.data)
    train = table["split"].eq("train")
    features = table.drop(columns=["pair", "person", "campaign", "split", "label"])

    leads = pd.read_csv(args.data / "pairs.csv", usecols=["pair", "lead_title", "lead_industry"]).set_index("pair")
    profile = leads["lead_title"].fillna("") + " " + leads["lead_industry"].fillna("")
    sequences = pd.read_json(args.data / "sequences.jsonl", lines=True).set_index("pair")
    recipient = table["pair"].map(profile).fillna("")
    message = table["pair"].map(sequences["steps"].map(first_message)).fillna("")

    train_texts = pd.concat([recipient[train], message[train]])
    vectorizers = {
        "text_match": TfidfVectorizer(max_features=20_000),
        "text_match_chars": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20_000),
    }
    for name, vectorizer in vectorizers.items():
        vectorizer.fit(train_texts)
        left, right = vectorizer.transform(recipient), vectorizer.transform(message)
        features[name] = np.asarray(left.multiply(right).sum(axis=1)).ravel()

    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=50, random_state=42,
    )
    model.fit(features.loc[train], table.loc[train, "label"])

    heldout = table["split"].isin(["val", "test"])
    scored = table.loc[heldout, ["pair", "split", "campaign", "label"]].copy()
    scored["score"] = model.predict_proba(features.loc[heldout])[:, 1]
    val = scored.loc[scored["split"].eq("val")]
    auc, lo, hi, _ = within_campaign_auc_ci(val["label"], val["score"], val["campaign"])
    print(f"text + chars: val AUC {auc:.4f} [{lo:.4f}, {hi:.4f}]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scored[["pair", "score"]].to_csv(args.out, index=False)
    print(f"Written {args.out}")


if __name__ == "__main__":
    main()
