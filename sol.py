from __future__ import annotations

import argparse
import pandas as pd
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from kairos_outreach.data import DATA_DIR
from kairos_outreach.features import build
from kairos_outreach.metric import within_campaign_auc_ci

OUT = Path(__file__).resolve().parent / "results" / "predictions" / "sol.csv"
SETTINGS = dict(max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=50,
                random_state=42)

def add_text_match(table, data_dir):
    data_dir = Path(data_dir)
    leads = pd.read_csv(
        data_dir / "pairs.csv", usecols=["pair", "lead_title", "lead_industry"]
    ).set_index("pair")
    lead_text = leads["lead_title"].fillna("") + " " + leads["lead_industry"].fillna("")

    sequences = pd.read_json(data_dir / "sequences.jsonl", lines=True).set_index("pair")

    def first_message(steps):
        if not isinstance(steps, list) or not steps:
            return ""
        first = steps[0]
        return " ".join(str(first.get(field) or "") for field in ("subject", "text"))

    message_text = sequences["steps"].map(first_message)
    recipient = table["pair"].map(lead_text).fillna("")
    message = table["pair"].map(message_text).fillna("")

    train = table["split"].eq("train")
    vectorizer = TfidfVectorizer(max_features=20_000)
    vectorizer.fit(pd.concat([recipient[train], message[train]]))

    recipient_vectors = vectorizer.transform(recipient)
    message_vectors = vectorizer.transform(message)
    similarity = recipient_vectors.multiply(message_vectors).sum(axis=1).A1
    return table.assign(text_match=similarity)

def main() -> None:
    ap = argparse.ArgumentParser(description="Lab2")
    ap.add_argument("--data", default=DATA_DIR, help="unpacked release (default: data/)")
    args = ap.parse_args()

    table = add_text_match(build(args.data), args.data)
    rank_columns = ["followers_log", "posts_per_30_days", "reactions_log_mean"]

    percentiles = (
        table.groupby(["split", "campaign"])[rank_columns]
        .rank(pct=True)
        .add_suffix("_campaign_pct")
    )

    table = table.join(percentiles)
    cols = [
        column
        for column in table.columns
        if column not in ("pair", "person", "campaign", "split", "label")
    ]
    train = table[table["split"] == "train"]
    model = HistGradientBoostingClassifier(**SETTINGS).fit(train[cols], train["label"])

    scored = table[table["split"].isin(["val", "test"])].copy()
    scored["score"] = model.predict_proba(scored[cols])[:, 1]
    for part in ("val", "test"):
        s = scored[scored["split"] == part]
        auc, lo, hi, n = within_campaign_auc_ci(s["label"], s["score"], s["campaign"])
        print(f"{part:5} AUC inside a campaign {auc:.4f} [{lo:.4f}, {hi:.4f}]   "
              f"{len(s):,} pairs, {int(s['label'].sum())} replies, {n} campaigns count")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    scored[["pair", "score"]].to_csv(OUT, index=False)
    print(f"written {OUT.relative_to(Path(__file__).resolve().parent)}")


if __name__ == "__main__":
    main()
