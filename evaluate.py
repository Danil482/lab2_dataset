"""Score predictions for the test pairs (or the val pairs).

    python evaluate.py --predictions my_predictions.csv

The CSV holds one row per pair: `pair` and `score`, any number where higher means more
likely to reply. Only the order inside each campaign matters. The baseline writes its own
to results/predictions/baseline.csv in this format.
"""

from __future__ import annotations

import argparse

import pandas as pd

from kairos_outreach.data import DATA_DIR, load_pairs
from kairos_outreach.metric import within_campaign_auc_ci


def main() -> None:
    ap = argparse.ArgumentParser(description="Score predictions against the labels.")
    ap.add_argument("--predictions", required=True, help="CSV: pair, score")
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--data", default=DATA_DIR, help="unpacked release (default: data/)")
    args = ap.parse_args()

    truth = load_pairs(args.data)
    truth = truth[truth["split"] == args.split]
    pred = pd.read_csv(args.predictions)
    if not {"pair", "score"} <= set(pred.columns):
        raise SystemExit("the CSV needs `pair` and `score` columns")
    if pred.duplicated("pair").any():
        raise SystemExit("some pairs are scored twice")
    both = truth.merge(pred[["pair", "score"]], on="pair", how="left")
    missing = int(both["score"].isna().sum())
    if missing:
        raise SystemExit(f"{missing:,} of {len(truth):,} {args.split} pairs have no score; "
                         "every one needs a score")
    auc, lo, hi, n = within_campaign_auc_ci(both["label"], both["score"], both["campaign"])
    print(f"{args.split}: {len(both):,} pairs, {int(both['label'].sum())} replies, "
          f"{n} campaigns with a reply and a non-reply")
    print(f"  AUC inside a campaign  {auc:.4f}  [{lo:.4f}, {hi:.4f}]   (primary)")


if __name__ == "__main__":
    main()
