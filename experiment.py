from pathlib import Path
import json
import subprocess
import sys
import pandas as pd
import numpy as np
from kairos_outreach.metric import campaign_counts, within_campaign_auc_ci
from models import NAMES, fit_score


def official(data, *args):
    cmd = [sys.executable, *map(str, args), "--data", str(Path(data).resolve())]
    done = subprocess.run(cmd, text=True, capture_output=True)
    if done.returncode:
        raise RuntimeError(done.stderr or done.stdout)
    print(done.stdout.strip())
    return done.stdout


def lock(table, out):
    out = Path(out)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "validation.csv")
    if not np.isfinite(table.val_auc).all():
        raise ValueError("Invalid validation AUC")
    best = table.drop(index="baseline").val_auc.idxmax()
    decision = dict(model=best, name=NAMES[best], val_auc=float(table.at[best,"val_auc"]),
                    criterion="maximum validation AUC of nine candidates", seed=42,
                    data_split="official", previous_test_seen=True)
    (out / "selection.json").write_text(json.dumps(decision, indent=2)+"\n")
    return best


def submit(source, view, valid_scores, out):
    out = Path(out)
    best = json.loads((out / "selection.json").read_text())["model"]
    k = source.keys
    tr, va, te = [np.flatnonzero(k.split == p) for p in ("train", "val", "test")]
    hold = np.r_[va, te]
    test_scores = fit_score(source, tr, te, view)[best]
    raw = np.r_[valid_scores.loc[va, best], test_scores.loc[te]]
    pred = pd.DataFrame({"pair": k.pair.iloc[hold].to_numpy(), "score": raw})
    if not pred.pair.is_unique or not np.isfinite(pred.score).all():
        raise ValueError("Invalid CSV")
    pred.to_csv(out / "predictions" / "submission.csv", index=False)
    return pred


def paired_interval(data, n_boot=5000, seed=42):
    a = campaign_counts(data.label, data.score, data.campaign)
    b = campaign_counts(data.label, data.baseline, data.campaign).loc[a.index]
    if a.empty or not a.twos.equals(b.twos):
        raise ValueError("Incompatible campaign counts")
    twos = a.twos.to_numpy()
    delta = (a.concordant - b.concordant).to_numpy()
    draws = np.random.default_rng(seed).integers(0, len(a), (n_boot, len(a)))
    boot = delta[draws].sum(1) / twos[draws].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"delta": float(delta.sum() / twos.sum()), "lo": float(lo), "hi": float(hi),
            "improved": int((delta > 0).sum()), "tied": int((delta == 0).sum()),
            "points_won": float(delta[delta > 0].sum()), "points_lost": float(-delta[delta < 0].sum()),
            "declined": int((delta < 0).sum()), "comparisons": int(twos.sum()),
            "largest_weight": float(twos.max() / twos.sum())}


def evaluate_locked(pairs, out, baseline_path=None):
    out = Path(out)
    best = json.loads((out / "selection.json").read_text())["model"]
    prediction = pd.read_csv(out / "predictions" / "submission.csv", float_precision="round_trip")
    base = pd.read_csv(baseline_path or out / "predictions" / "baseline.csv",
                       float_precision="round_trip").rename(columns={"score": "baseline"})
    held = pairs.loc[pairs.split != "train", ["pair", "split", "campaign", "label"]]
    if set(held.pair) != set(prediction.pair) or set(held.pair) != set(base.pair):
        raise ValueError("Expected predictions for exactly the validation and test pairs")
    d = held.merge(prediction, on="pair", validate="1:1").merge(base, on="pair", validate="1:1")
    if not np.isfinite(d[["score", "baseline"]]).all().all():
        raise ValueError("Missing or invalid predictions")
    rows = []
    for split in ["val", "test"]:
        part = d[d.split == split]
        for name, col in [("baseline", "baseline"), (best, "score")]:
            auc, lo, hi, n = within_campaign_auc_ci(part.label, part[col], part.campaign)
            rows.append((split, name, auc, lo, hi, n))
    summary = pd.DataFrame(rows, columns=["split", "model", "auc", "lo", "hi", "campaigns"])
    diff = paired_interval(d.loc[d.split == "test"])
    summary.to_csv(out / "metrics.csv", index=False)
    (out / "paired_test.json").write_text(json.dumps(diff, indent=2) + "\n")
    return summary, diff


def contributions(pairs, out):
    d = pairs.loc[pairs.split.eq("test"), ["pair", "label", "campaign"]].copy()
    tables = []
    for tag in ["baseline", "submission"]:
        pred = pd.read_csv(Path(out) / "predictions" / f"{tag}.csv")
        z = d.merge(pred, on="pair", validate="1:1", how="left")
        if z.score.isna().any():
            raise ValueError("Missing test scores")
        tables.append(campaign_counts(z.label, z.score, z.campaign))
    base, mine = tables
    result = pd.DataFrame({"comparisons": base.twos,
                           "change": mine.concordant - base.concordant})
    return result.sort_values(["change", "comparisons"]).reset_index(drop=True)
