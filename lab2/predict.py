"""Recreate selected-model predictions without evaluating labels."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from lab2.data import DEFAULT_DATA, OUT, load_frame
from lab2.experiment import cat_frame, embedding_features, percentile_scores


def member_scores(name, cache, part, shared):
    bundle = joblib.load(OUT / "models" / f"{name}.joblib")
    if bundle["signature"] != cache["signature"]: raise RuntimeError("Stale model")
    mask = (cache["frame"].split == part).to_numpy()
    frame = cache["frame"].loc[mask]
    cfg, cols, model = bundle["config"], bundle["columns"], bundle["model"]
    kind = cfg["kind"]
    if kind == "hgb": return model.predict_proba(frame[cols])[:,1]
    if kind in ("linear", "text", "embed_linear"):
        prep = bundle["preprocessor"]
        x = sparse.csr_matrix(prep.transform(frame)) if prep is not None else sparse.csr_matrix((len(frame),0))
        if kind == "text":
            text = (frame.profile_text + " " + frame.post_text).tolist()
            x = sparse.hstack([x, *[v.transform(text) for v in bundle["vectorizers"]]], format="csr")
        if kind == "embed_linear":
            if "embed" not in shared: shared["embed"] = embedding_features(cache)
            x = sparse.hstack([x, shared["embed"][mask]], format="csr")
        return model.predict_proba(x)[:,1]
    x = cat_frame(frame, cols)
    if kind.startswith("embed"):
        if "embed" not in shared: shared["embed"] = embedding_features(cache)
        v = shared["embed"][mask]
        x = pd.concat([x.reset_index(drop=True), pd.DataFrame(v,columns=[f"embedding_{i}" for i in range(v.shape[1])])],axis=1)
    return model.predict(x) if kind in ("rank", "embed_rank") else model.predict_proba(x)[:,1]


def selected_scores(cache, part, selection):
    if selection["signature"] != cache["signature"]: raise RuntimeError("Stale selection")
    frame = cache["frame"]; frame = frame[frame.split == part]
    shared = {}; score = np.zeros(len(frame))
    for name, weight in zip(selection["members"], selection["weights"]):
        s = member_scores(name,cache,part,shared)
        if selection["transform"] == "campaign_percentile": s = percentile_scores(frame,s)
        score += weight*s
    assert np.isfinite(score).all()
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default=DEFAULT_DATA)
    p.add_argument("--split",choices=["val","test"],default="test")
    p.add_argument("--output",required=True)
    args = p.parse_args(); cache = load_frame(args.data)
    selection = json.loads((OUT / "selection.json").read_text())
    s = selected_scores(cache,args.split,selection)
    frame = cache["frame"]; frame = frame[frame.split == args.split]
    pd.DataFrame(dict(pair=frame.pair,score=s)).to_csv(args.output,index=False)
    print(f"Written {len(frame)} {args.split} predictions to {args.output}")


if __name__ == "__main__": main()
