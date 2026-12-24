from pathlib import Path

import pandas as pd

from kairos_outreach.data import DATA_DIR, load_pairs
from kairos_outreach.metric import within_campaign_auc

from .ensemble import predict, predict_baseline
from .features import course_features, prepare_features, read_tables

OUTPUT = Path(__file__).resolve().parents[1] / "results" / "predictions" / "solution.csv"


def data_path(path=None):
    options = [path] if path else [
        DATA_DIR, DATA_DIR.parent.parent / "data" / "lab2_core", DATA_DIR / "lab2_core"
    ]
    for folder in options:
        if (Path(folder) / "pairs.csv").is_file():
            return Path(folder).resolve()
    raise FileNotFoundError("Specify the directory containing pairs.csv")


def save_predictions(predictions, root, output=OUTPUT):
    if output.suffix.lower() != ".csv" or output.resolve().is_relative_to(root):
        raise ValueError("Choose a CSV destination outside the dataset")
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output, index=False)
    print(f"Saved {len(predictions)} predictions to {output.name}")



def compare(root, baseline, predictions):
    truth = load_pairs(root).set_index("pair")
    result = pd.DataFrame(index=["val", "test"])
    for name, frame in [("Baseline", baseline), ("Solution", predictions)]:
        scores = frame.set_index("pair").score
        for split in result.index:
            rows = truth[truth.split == split]
            result.loc[split, name] = within_campaign_auc(
                rows.label, scores.loc[rows.index], rows.campaign
            )
    result["Gain"] = result["Solution"] - result["Baseline"]
    return result.round(4)
