"""The baseline: gradient boosting over columns that read no text and no media.

    python baseline.py

Trains on the train people, scores the val and test pairs, prints the AUC inside a campaign
with its interval, and writes results/predictions/baseline.csv (pair, score) for val and
test. Nothing is tuned: the settings below are fixed, seed 42.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier

from kairos_outreach.data import DATA_DIR
from kairos_outreach.features import build
from kairos_outreach.metric import within_campaign_auc_ci

OUT = Path(__file__).resolve().parent / "results" / "predictions" / "baseline.csv"
SETTINGS = dict(max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=50,
                random_state=42)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=DATA_DIR, help="unpacked release (default: data/)")
    args = ap.parse_args()

    table = build(args.data)
    cols = [c for c in table.columns if c not in ("pair", "person", "campaign", "split", "label")]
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
