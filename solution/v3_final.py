"""Lock the winning v3 CV configuration, refit once on full train, and evaluate val and test ONCE.

Strictly preserves all legacy files in MyDrive/lab2_work/ (final_lock.json, results.json, model_final.csv).
Writes all v3 lock, prediction, and evaluation outputs to MyDrive/lab2_work/v3/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import pyarrow
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", message="X does not have valid feature names")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from baseline import SETTINGS
from kairos_outreach.features import build as build_baseline_table
from kairos_outreach.metric import campaign_counts, within_campaign_auc_ci
from solution.v3_round2 import SEEDS, fit_predict_model, measure, paired_diff, save_json, scale


def git_head(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(data: Path, work: Path, evaluate_test: bool = False) -> None:
    v3_dir = work / "v3"
    repo_dir = Path(__file__).resolve().parent.parent
    lock_path = v3_dir / "v3_lock.json"
    pred_path = v3_dir / "model_v3_final.csv"
    base_pred_path = v3_dir / "baseline_repro.csv"
    result_path = v3_dir / "v3_final_results.json"

    env = dict(
        python=sys.version.split()[0],
        platform=platform.platform(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scikit_learn=sklearn.__version__,
        lightgbm=lightgbm.__version__,
        scipy=scipy.__version__,
        pyarrow=pyarrow.__version__,
        git_head=git_head(repo_dir),
    )

    # 1. Create or load immutable lock from Round 2 train-only CV report
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
    else:
        r2 = json.loads((v3_dir / "exp_round2.json").read_text())
        champ = r2["champion"]
        fset_name = champ["feature_set"]
        cols = r2["feature_set_columns"][fset_name]
        lock = dict(
            locked_from="exp_round2.json",
            env=env,
            champion_tag=champ["tag"],
            feature_set=fset_name,
            n_features=len(cols),
            feature_columns=cols,
            components=champ["components"],
            seeds=list(SEEDS),
            preprocessing_order=[
                "1. features.parquet (official 63 base/lead/activity/rel features)",
                "2. features_v3.parquet (rel2, graph, prof2, inter computed from unlabeled release tables)",
                "3. campaign_twos_weights on train only (w_pos=n_c-pos_c, w_neg=pos_c per campaign)",
                "4. pairwise_c002 uses train-only empirical CDF + hinge + missingness indicator",
                "5. per-split z-score standardization of each component before fixed weighted sum",
            ],
            cv_person_5fold=champ["cv"],
            cv_per_fold=champ["per_fold"],
            cv_mean_fold_auc=champ["mean_fold_auc"],
            cv_lco_5fold=champ.get("lco_5fold"),
            cv_diff_vs_official=champ["diff_vs_official"],
            cv_diff_vs_blend=champ["diff_vs_blend"],
            cv_diff_vs_baseline=champ.get("diff_vs_baseline"),
            inductive_sanity_check=r2["inductive_sanity_check"],
            features_parquet_sha256=sha256_file(work / "features.parquet"),
            features_v3_parquet_sha256=sha256_file(v3_dir / "features_v3.parquet"),
        )
        save_json(lock_path, lock)
        print(f"Locked v3 champion: {lock['champion_tag']} (OOF={lock['cv_person_5fold']['auc']:.5f})", flush=True)

    # 2. Load pairs and feature matrices (keep labels strictly masked for fit!)
    pairs = pd.read_csv(
        data / "pairs.csv", keep_default_na=False,
        usecols=["pair", "person", "campaign", "split", "label"],
    )
    pairs["label"] = pd.to_numeric(pairs["label"], errors="coerce").astype(int)

    f_base = pd.read_parquet(work / "features.parquet").set_index("pair").loc[pairs["pair"]].reset_index(drop=True)
    f_v3 = pd.read_parquet(v3_dir / "features_v3.parquet").set_index("pair").loc[pairs["pair"]].reset_index(drop=True)
    all_x = pd.concat([f_base, f_v3], axis=1)

    train_idx = np.flatnonzero(pairs["split"].eq("train"))
    hold_idx = np.flatnonzero(pairs["split"].isin(["val", "test"]))
    train_rows = pairs.iloc[train_idx].reset_index(drop=True)
    hold_meta = pairs.iloc[hold_idx][["pair", "split"]].reset_index(drop=True)

    # 3. Fit locked v3 champion ONCE on train -> predict val & test
    if not pred_path.exists():
        cols = lock["feature_columns"]
        X_tr = all_x.iloc[train_idx][cols].to_numpy(dtype=np.float32)
        X_ho = all_x.iloc[hold_idx][cols].to_numpy(dtype=np.float32)

        comp_raw = {}
        for comp_name, _w in lock["components"]:
            mkind = comp_name.removesuffix("_bag3")
            seeds = tuple(lock["seeds"]) if comp_name.endswith("_bag3") else (42,)
            print(f"Fitting locked component {comp_name} ({mkind}, seeds={seeds}) on full train...", flush=True)
            comp_raw[comp_name] = fit_predict_model(mkind, X_tr, X_ho, train_rows, seeds=seeds)

        final_score = np.empty(len(hold_idx), dtype=np.float64)
        for part in ("val", "test"):
            ix = hold_meta["split"].eq(part).to_numpy()
            final_score[ix] = sum(w * scale(comp_raw[name][ix]) for name, w in lock["components"])

        out_df = hold_meta[["pair"]].assign(score=final_score)
        tmp = pred_path.with_suffix(".tmp.csv")
        out_df.to_csv(tmp, index=False)
        tmp.replace(pred_path)
        print(f"Wrote {pred_path} ({len(out_df)} rows)", flush=True)

    # 4. Reproduce exact upstream baseline.py in the SAME environment
    if not base_pred_path.exists():
        print("Reproducing upstream baseline.py in identical environment...", flush=True)
        b_table = build_baseline_table(data)
        b_cols = [c for c in b_table.columns if c not in ("pair", "person", "campaign", "split", "label")]
        b_tr = b_table[b_table["split"] == "train"]
        b_model = HistGradientBoostingClassifier(**SETTINGS).fit(b_tr[b_cols], b_tr["label"])
        b_ho = b_table[b_table["split"].isin(["val", "test"])][["pair"]].copy()
        b_ho["score"] = b_model.predict_proba(b_table[b_table["split"].isin(["val", "test"])][b_cols])[:, 1]
        tmp = base_pred_path.with_suffix(".tmp.csv")
        b_ho.to_csv(tmp, index=False)
        tmp.replace(base_pred_path)
        print(f"Wrote {base_pred_path} ({len(b_ho)} rows)", flush=True)

    # 5. Evaluate val (and test ONLY if --evaluate-test is explicitly passed!)
    v3_pred = pd.read_csv(pred_path)
    base_pred = pd.read_csv(base_pred_path)
    v1_pred_path = work / "model_final.csv"
    v1_pred = pd.read_csv(v1_pred_path) if v1_pred_path.exists() else None

    splits_to_eval = ["val", "test"] if evaluate_test else ["val"]
    eval_report = dict(
        env=env,
        champion_tag=lock["champion_tag"],
        feature_set=lock["feature_set"],
        n_features=lock["n_features"],
        components=lock["components"],
        seeds=lock["seeds"],
        cv_person_5fold=lock["cv_person_5fold"],
        cv_per_fold=lock["cv_per_fold"],
        cv_mean_fold_auc=lock["cv_mean_fold_auc"],
        cv_lco_5fold=lock["cv_lco_5fold"],
        cv_diff_vs_official=lock["cv_diff_vs_official"],
        cv_diff_vs_blend=lock["cv_diff_vs_blend"],
        cv_diff_vs_baseline=lock["cv_diff_vs_baseline"],
        inductive_sanity_check=lock["inductive_sanity_check"],
        predictions_csv=dict(
            path=str(pred_path.name),
            rows=int(len(v3_pred)),
            sha256=sha256_file(pred_path),
        ),
        evaluate_py_stdout={},
    )

    for part in splits_to_eval:
        sub = pairs[pairs["split"] == part].reset_index(drop=True)
        j_v3 = sub.merge(v3_pred, on="pair", validate="one_to_one")
        j_base = sub.merge(base_pred, on="pair", validate="one_to_one")
        assert len(j_v3) == len(sub) and np.isfinite(j_v3["score"]).all()
        assert len(j_base) == len(sub) and np.isfinite(j_base["score"]).all()

        part_rec = dict(
            v3_final=measure(j_v3, j_v3["score"].to_numpy()),
            baseline_repro=measure(j_base, j_base["score"].to_numpy()),
            paired_v3_vs_baseline=paired_diff(j_v3, j_v3["score"].to_numpy(), j_base["score"].to_numpy()),
        )
        if v1_pred is not None:
            j_v1 = sub.merge(v1_pred, on="pair", validate="one_to_one")
            part_rec["v1_official_hist"] = measure(j_v1, j_v1["score"].to_numpy())
            part_rec["paired_v3_vs_v1"] = paired_diff(j_v3, j_v3["score"].to_numpy(), j_v1["score"].to_numpy())
        eval_report[part] = part_rec

        # Verify official evaluate.py CLI on this split
        cmd = [sys.executable, "evaluate.py", "--predictions", str(pred_path), "--data", str(data)]
        if part == "val":
            cmd.extend(["--split", "val"])
        proc = subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True, check=True)
        eval_report["evaluate_py_stdout"][part] = proc.stdout.strip()

    save_json(result_path, eval_report)
    print(json.dumps(eval_report, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--evaluate-test", action="store_true",
                    help="Evaluate locked model on test ONCE (only after val confirmation).")
    args = ap.parse_args()
    with threadpool_limits(limits=min(4, os.cpu_count() or 2)):
        run(args.data, args.work, evaluate_test=args.evaluate_test)
