"""Inspect Round 1/2 reports, top feature importances, and apples-to-apples train-only vs full-unlabeled check."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from solution.v3_round2 import campaign_twos_weights


def main():
    work = Path("/content/drive/MyDrive/lab2_work")
    v3 = work / "v3"
    r1 = json.loads((v3 / "exp_round1.json").read_text())
    r2 = json.loads((v3 / "exp_round2.json").read_text())

    print("=== TOP 25 NEW UNIVARIATE FEATURES (Round 1) ===")
    for row in r1["top30_new_univariate"][:25]:
        print(f"  {row['feature']:46s} cov={row['cov']:.2f} all={row['auc_all']:.4f} obs={row['auc_obs']:.4f}")

    print("\n=== CHAMPION SUMMARY (Round 2) ===")
    ch = r2["champion"]
    print(json.dumps({k: ch[k] for k in ["tag", "feature_set", "components", "cv", "per_fold", "mean_fold_auc", "lco_5fold", "diff_vs_official", "diff_vs_blend", "diff_vs_baseline"] if k in ch}, indent=2))

    print("\n=== CHAMPION ERROR DECOMPOSITION vs OFFICIAL HIST ===")
    for k, rows in r2["champion_error_decomposition"].items():
        print(f"\n--- {k} ---")
        for row in rows:
            print(f"  {row['group']:20s} n={row['n_rows']:5d} pos={row['n_pos']:3d} wtwos={row['within_twos']:6d} off={row['within_auc_official']:.3f} champ={row['within_auc_champion']:.3f} d={row['delta']:+.3f}")

    # Top 25 LightGBM twos_b feature importances on C2 (train only)
    pairs = pd.read_csv("/content/lab2_v3_data/pairs.csv", keep_default_na=False,
                        usecols=["pair", "person", "campaign", "split", "label"])
    pairs["label"] = pd.to_numeric(pairs["label"], errors="coerce")
    f_base = pd.read_parquet(work / "features.parquet").set_index("pair").loc[pairs["pair"]].reset_index(drop=True)
    f_v3 = pd.read_parquet(v3 / "features_v3.parquet").set_index("pair").loc[pairs["pair"]].reset_index(drop=True)
    all_x = pd.concat([f_base, f_v3], axis=1)
    tr = pairs["split"].eq("train").to_numpy()
    cols = r2["feature_set_columns"][ch["feature_set"]]
    tr_rows = pairs.loc[tr].reset_index(drop=True)
    X_tr = all_x.loc[tr, cols].to_numpy(dtype=np.float32)
    y_tr = tr_rows["label"].to_numpy(dtype=int)
    w = campaign_twos_weights(tr_rows)
    m = LGBMClassifier(
        n_estimators=400, learning_rate=0.02, num_leaves=6, min_child_samples=100,
        subsample=0.75, subsample_freq=1, colsample_bytree=0.4,
        reg_alpha=2.0, reg_lambda=25.0, verbosity=-1, random_state=42, n_jobs=2,
    )
    m.fit(X_tr, y_tr, sample_weight=w)
    imp = pd.Series(m.booster_.feature_importance(importance_type="gain"), index=cols).sort_values(ascending=False)
    print("\n=== TOP 30 LGBM_TWOS_B GAIN IMPORTANCES ON C2 ===")
    for feat, val in imp.head(30).items():
        print(f"  {feat:48s} {val:10.1f}")


if __name__ == "__main__":
    main()
