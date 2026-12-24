"""Evaluate the frozen winner once, then export compact submission results."""

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from kairos_outreach.metric import campaign_counts
from lab2.data import DEFAULT_DATA, OUT, ROOT, load_frame
from lab2.experiment import CONFIGS, metrics, write_json
from lab2.predict import member_scores, selected_scores


def paired_campaign_bootstrap(frame, new, baseline):
    a = campaign_counts(frame.label, new, frame.campaign)
    b = campaign_counts(frame.label, baseline, frame.campaign).loc[a.index]
    assert np.array_equal(a.twos, b.twos)
    rng = np.random.default_rng(42)
    draw = rng.integers(0,len(a),size=(2000,len(a)))
    delta = ((a.concordant.to_numpy()-b.concordant.to_numpy())[draw].sum(axis=1)
             / a.twos.to_numpy()[draw].sum(axis=1))
    return np.percentile(delta,[2.5,97.5]).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--data",default=DEFAULT_DATA)
    args = p.parse_args()
    if (OUT / "final_test.json").exists(): raise SystemExit("Final test already evaluated; use lab2.predict for inference.")
    selection = json.loads((OUT / "selection.json").read_text())
    cache = load_frame(args.data); frame = cache["frame"]; test = frame[frame.split == "test"]
    score = selected_scores(cache,"test",selection)
    baseline = member_scores("baseline",cache,"test",{})
    # Confirm the cached baseline pipeline reproduces the unchanged script's output.
    old = pd.read_csv(ROOT / "results" / "predictions" / "baseline.csv").set_index("pair").score
    for part in ("val","test"):
        current = member_scores("baseline",cache,part,{})
        rows = frame[frame.split == part]
        if not np.allclose(current,old.loc[rows.pair],rtol=0,atol=1e-14):
            raise RuntimeError("Baseline features/predictions differ from the unchanged script")
    result = dict(author="Redkin Danil", completed_utc=datetime.now(timezone.utc).isoformat(),
        selected_model=selection["name"], members=selection["members"], weights=selection["weights"],
        score_transform=selection["transform"], validation_auc=selection["auc"],
        test=metrics(test,score), baseline_same_test=metrics(test,baseline),
        delta_ci95=paired_campaign_bootstrap(test,score,baseline), bootstrap_resamples=2000,
        seed=42, split="split.json, fixed person-disjoint 8:1:1",
        candidate_count=selection["candidate_count"],
        selected_configs={n:CONFIGS[n] for n in selection["members"]})
    result["auc_delta"] = result["test"]["auc"]-result["baseline_same_test"]["auc"]
    prediction = pd.DataFrame(dict(pair=test.pair,score=score))
    assert len(prediction) == 2727 and not prediction.pair.duplicated().any()
    prediction.to_csv(OUT / "predictions_test.csv",index=False)
    write_json(OUT / "final_test.json",result)
    submission = ROOT / "submission"; submission.mkdir(exist_ok=True)
    prediction.to_csv(submission / "predictions_test.csv",index=False)
    records = json.loads((OUT / "validation_results.json").read_text())
    comparison = [dict(model=n,split="val",auc=r["auc"],ci95_low=r["ci95"][0],ci95_high=r["ci95"][1],
        pairs=r["pairs"],replies=r["replies"],campaigns=r["campaigns"]) for n,r in records.items()]
    for name,r in (("baseline",result["baseline_same_test"]),(selection["name"],result["test"])):
        comparison.append(dict(model=name,split="test",auc=r["auc"],ci95_low=r["ci95"][0],
            ci95_high=r["ci95"][1],pairs=r["pairs"],replies=r["replies"],campaigns=r["campaigns"]))
    pd.DataFrame(comparison).to_csv(submission / "comparison.csv",index=False)
    print(json.dumps(result,indent=2))


if __name__ == "__main__": main()
