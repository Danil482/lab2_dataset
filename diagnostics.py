import json
from pathlib import Path

import numpy as np
import pandas as pd

from kairos_outreach.metric import campaign_counts
from kairos_outreach.data import load_pairs, load_people


def compare(rows):
    pairs = rows[rows.label == 1].merge(
        rows[rows.label == 0], on="campaign", suffixes=("_yes", "_no")
    )
    if pairs.empty:
        raise ValueError("No mixed-label campaigns")
    for col in ("model", "baseline"):
        margin = pairs[col + "_yes"] - pairs[col + "_no"]
        pairs[col] = 0.5 + 0.5 * np.sign(margin)
    pairs["net"] = pairs.model - pairs.baseline
    by = pairs.groupby("campaign").net.agg(["size", "sum"])
    net = float(pairs.net.sum())
    omitted = (net - by["sum"]) / (len(pairs) - by["size"])
    both = pairs[pairs.has_profile_yes.eq(1) & pairs.has_profile_no.eq(1)]
    return dict(
        n=len(pairs),
        campaigns=len(by),
        repliers=int(pairs.person_yes.nunique()),
        baseline=float(pairs.baseline.mean()),
        model=float(pairs.model.mean()),
        net=net,
        largest_gain=float(by["sum"].max()),
        max_loss=float(by["sum"].min()),
        profiled=len(both),
        profiled_net=float(both.net.sum()),
        leave_one_out=[float(omitted.min()), float(omitted.max())] if len(by) > 1 else [],
    )


def verify(data, results):
    results = Path(results)
    folder = results / "experiment"
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    decision = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    if any(metrics[k] != decision[k] for k in ("val", "selected")):
        raise ValueError("Selection and evaluation disagree")
    truth = load_pairs(data)
    if (
        truth.duplicated(["person", "campaign"]).any()
        or truth.groupby("person").split.nunique().max() != 1
    ):
        raise ValueError("Invalid pair key or split")
    ref = truth[truth.split.isin(["val", "test"])][["split", "person", "campaign", "label", "pair"]]
    ref = ref.merge(
        load_people(data)[["person", "has_profile"]],
        on="person",
        how="left",
        validate="many_to_one",
    )
    for col, path in [
        ("model", folder / "predictions/model.csv"),
        ("baseline", results / "predictions/baseline.csv"),
        ("refit", folder / "predictions/baseline.csv"),
    ]:
        pred = pd.read_csv(path)
        if (
            list(pred.columns) != ["pair", "score"]
            or not pred.pair.is_unique
            or set(pred.pair) != set(ref.pair)
            or not np.isfinite(pred.score).all()
        ):
            raise ValueError("Invalid predictions in " + str(path))
        ref = ref.merge(pred.rename(columns={"score": col}), on="pair", validate="one_to_one")
    if not np.allclose(ref.baseline, ref.refit, atol=1e-12, rtol=0):
        raise ValueError("Baseline predictions do not match the official script")
    out = {}
    for part in ("val", "test"):
        stats = compare(ref[ref.split == part])
        for col, name in [("model", metrics["selected"]), ("baseline", "Baseline")]:
            auc, _, _, n = metrics[part][name]
            if stats["campaigns"] != n or abs(stats[col] - auc) > 1e-10:
                raise ValueError("Direct count and official metric disagree")
        out[part] = stats
    (folder / "diagnostics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("AUC and baseline predictions verified")
    return out


def bootstrap_delta(rows, new, ref):
    a = campaign_counts(rows.label, new, rows.campaign)
    b = campaign_counts(rows.label, ref, rows.campaign).loc[a.index]
    diff = (a.concordant - b.concordant).to_numpy()
    den = a.twos.to_numpy()
    choices = np.random.default_rng(42).integers(len(a), size=(5000, len(a)))
    draws = diff[choices].sum(axis=1) / den[choices].sum(axis=1)
    return [float(diff.sum() / den.sum()), *np.quantile(draws, [0.025, 0.975]).tolist()]


def describe_comparisons(rows, new, ref):
    a = campaign_counts(rows.label, new, rows.campaign)
    b = campaign_counts(rows.label, ref, rows.campaign).loc[a.index]
    mass = a.twos.sum()
    change = a.concordant - b.concordant
    return dict(
        comparisons=int(mass),
        won=int((change > 0).sum()),
        lost=int((change < 0).sum()),
        tied=int((change == 0).sum()),
        largest_share=float(a.twos.max() / mass),
        macro_delta=float((change / a.twos).mean()),
    )
