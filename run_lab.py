import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

from kairos_outreach.data import DATA_DIR
from kairos_outreach.features import build
from kairos_outreach.metric import within_campaign_auc_ci
from activity import activity
from calendar_features import calendar_features
from semantic import enrich, weights
from models import candidates, validate, shortlist, predict
from signals import KEYS
from diagnostics import verify, bootstrap_delta, describe_comparisons

ROOT = Path(__file__).resolve().parent


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def select(keys, tables, cv, out):
    names, pooled = shortlist(cv)
    train = np.flatnonzero(keys.split.eq("train"))
    val = np.flatnonzero(keys.split.eq("val"))
    pred = predict(keys, tables, train, val, ["Reference"] + names)
    rows = keys.iloc[val]
    metrics = {
        ("Baseline" if k == "Reference" else k): within_campaign_auc_ci(
            rows.label, s, rows.campaign
        )
        for k, s in pred.items()
    }
    best = max(names, key=lambda n: metrics[n][0])
    choice = dict(selected=best, shortlist=names, cv=pooled, val=metrics)
    out.mkdir(exist_ok=True, parents=True)
    cv.to_csv(out / "folds.csv", index=False)
    save(out / "selection.json", choice)
    print(f"Selected {best} (validation AUC {metrics[best][0]:.4f})", flush=True)
    return choice, pred


def assess(keys, tables, choice, valid, out):
    train = np.flatnonzero(keys.split.eq("train"))
    test = np.flatnonzero(keys.split.eq("test"))
    val = np.flatnonzero(keys.split.eq("val"))
    selected = choice["selected"]
    scores = predict(keys, tables, train, test, ["Reference", selected])
    dest = out / "predictions"
    dest.mkdir(exist_ok=True, parents=True)
    both = np.r_[val, test]
    result = {}
    rows = keys.iloc[test]
    for name, key, file in [("Reference", "Baseline", "baseline"), (selected, selected, "model")]:
        pairs = keys.iloc[both][["pair"]].copy()
        pairs["score"] = np.r_[valid[name], scores[name]]
        if not pairs.pair.is_unique or not np.isfinite(pairs.score).all():
            raise ValueError("Bad predictions")
        pairs.to_csv(dest / (file + ".csv"), index=False)
        result[key] = within_campaign_auc_ci(rows.label, scores[name], rows.campaign)
    args = (rows, scores[selected], scores["Reference"])
    summary = dict(
        **choice,
        test=result,
        delta=bootstrap_delta(*args),
        breakdown=describe_comparisons(*args),
        counts={
            s: [len(g), int(g.label.sum()), g.person.nunique()] for s, g in keys.groupby("split")
        },
    )
    save(out / "metrics.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the outreach models")
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="Folder containing pairs.csv")
    parser.add_argument("--encoder", type=Path, default=ROOT / "encoder", help="MiniLM folder")
    args = parser.parse_args()
    data = args.data.resolve()
    weights(args.encoder)

    def run(*parts):
        subprocess.run([sys.executable, *parts], cwd=ROOT, check=True)

    run("-m", "kairos_outreach.check", "--data", data)
    run("baseline.py", "--data", data)
    dest = ROOT / "results" / "experiment"
    base = build(data)
    keys = base[KEYS]
    if (
        not keys.pair.is_unique
        or keys.duplicated(["person", "campaign"]).any()
        or keys.groupby("person").split.nunique().max() != 1
    ):
        raise ValueError("Invalid split")
    tables = candidates(
        base, activity(base, data), calendar_features(base, data), enrich(base, data, args.encoder)
    )
    cv = validate(keys, tables)
    decision, valid = select(keys, tables, cv, dest)
    assess(keys, tables, decision, valid, dest)
    for part in ("val", "test"):
        run(
            "evaluate.py",
            "--data",
            data,
            "--split",
            part,
            "--predictions",
            dest / "predictions/model.csv",
        )
    verify(data, ROOT / "results")


if __name__ == "__main__":
    main()
