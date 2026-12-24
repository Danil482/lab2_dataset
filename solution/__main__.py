import argparse
from pathlib import Path

from kairos_outreach.metric import within_campaign_auc_ci

from . import OUTPUT, data_path, predict, prepare_features, read_tables, save_predictions


def main():
    parser = argparse.ArgumentParser(description="Predict replies within outreach campaigns")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--minilm", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    root = data_path(args.data)
    pairs = read_tables(root)
    features = prepare_features(root, pairs, folder=args.minilm)
    predictions = predict(pairs, features)
    val = pairs.loc[pairs.split == "val"]
    scores = predictions.loc[val.index, "score"]
    auc, lo, hi, _ = within_campaign_auc_ci(val.label, scores, val.campaign)
    print(f"Validation AUC: {auc:.4f} [{lo:.4f}, {hi:.4f}]")
    save_predictions(predictions, root, args.output)


if __name__ == "__main__":
    main()
