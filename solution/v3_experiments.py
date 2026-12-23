"""Stage 2/3 v3 experiments: isolated feature-group ablations & pre-registered model comparison.

Strictly train-only 5-fold GroupKFold(5) by person (reusing v3/folds.parquet) +
secondary 5-fold leave-campaign-group-out check. Val and test labels are NEVER touched here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from baseline import SETTINGS
from kairos_outreach.metric import campaign_counts, within_campaign_auc, within_campaign_auc_ci


def _sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_sanitize(obj), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def measure(rows: pd.DataFrame, score: np.ndarray) -> dict:
    auc, lo, hi, n = within_campaign_auc_ci(rows.label, score, rows.campaign)
    return dict(auc=float(auc), ci95=[float(lo), float(hi)], campaigns=int(n))


def paired_diff(rows: pd.DataFrame, score_a: np.ndarray, score_b: np.ndarray,
                n_boot: int = 1000, seed: int = 42) -> dict:
    ga = campaign_counts(rows.label, score_a, rows.campaign)
    gb = campaign_counts(rows.label, score_b, rows.campaign).reindex(ga.index)
    ca = ga["concordant"].to_numpy()
    cb = gb["concordant"].to_numpy()
    tw = ga["twos"].to_numpy()
    diff = float((ca.sum() - cb.sum()) / tw.sum())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ga), size=(n_boot, len(ga)))
    boot = (ca[draws].sum(axis=1) - cb[draws].sum(axis=1)) / tw[draws].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(diff=diff, ci95=[float(lo), float(hi)], p_gt0=float(np.mean(boot > 0)))


def scale(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    return (s - s.mean()) / max(s.std(), 1e-12)


def campaign_twos_weights(rows: pd.DataFrame) -> np.ndarray:
    """Balance positives and negatives per campaign with total mass proportional to twos = pos * neg."""
    y = rows["label"].to_numpy(dtype=int)
    grp = rows.groupby("campaign")["label"]
    n = grp.transform("size").to_numpy(dtype=np.float64)
    pos = grp.transform("sum").to_numpy(dtype=np.float64)
    neg = n - pos
    w = np.where(y == 1, neg, pos)
    # Zero out campaigns with no positives or no negatives (they have 0 twos!)
    w = np.where((pos > 0) & (neg > 0), w, 0.0)
    mean_w = w[w > 0].mean() if np.any(w > 0) else 1.0
    return w / max(mean_w, 1e-12)


def cdf_transform(xtrain: np.ndarray, xtarget: np.ndarray) -> np.ndarray:
    """Fold-fitted empirical CDF + hinge + missingness indicator (pure numpy, fast)."""
    cols = []
    for j in range(xtrain.shape[1]):
        tr_col = xtrain[:, j]
        obs = np.sort(tr_col[np.isfinite(tr_col)])
        v = xtarget[:, j]
        na = ~np.isfinite(v)
        if len(obs) == 0:
            continue
        rank = np.searchsorted(obs, np.where(na, 0.0, v)) / float(len(obs))
        rank[na] = 0.5
        cols.append(rank)
        cols.append(np.maximum(0.0, rank - 0.5))
        if np.any(~np.isfinite(tr_col)):
            cols.append(na.astype(np.float32))
    return np.column_stack(cols).astype(np.float32)


def fit_predict_model(kind: str, x_tr: np.ndarray, x_va: np.ndarray, tr_rows: pd.DataFrame) -> np.ndarray:
    y = tr_rows["label"].to_numpy(dtype=int)

    if kind == "hist_orig":
        m = HistGradientBoostingClassifier(**SETTINGS).fit(x_tr, y)
        return m.decision_function(x_va)

    if kind == "hist_reg_a":
        cfg = dict(
            max_iter=250, learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=80,
            l2_regularization=5.0, max_features=0.7, early_stopping=False, random_state=42,
        )
        return HistGradientBoostingClassifier(**cfg).fit(x_tr, y).decision_function(x_va)

    if kind == "hist_reg_b":
        cfg = dict(
            max_iter=300, learning_rate=0.02, max_leaf_nodes=10, min_samples_leaf=100,
            l2_regularization=10.0, max_features=0.6, early_stopping=False, random_state=42,
        )
        return HistGradientBoostingClassifier(**cfg).fit(x_tr, y).decision_function(x_va)

    if kind == "hist_shallow":
        cfg = dict(
            SETTINGS, max_leaf_nodes=6, max_iter=220, min_samples_leaf=100,
            l2_regularization=3.0, early_stopping=False,
        )
        return HistGradientBoostingClassifier(**cfg).fit(x_tr, y).decision_function(x_va)

    if kind == "hist_twos":
        w = campaign_twos_weights(tr_rows)
        cfg = dict(
            max_iter=250, learning_rate=0.025, max_leaf_nodes=7, min_samples_leaf=80,
            l2_regularization=8.0, max_features=0.7, early_stopping=False, random_state=42,
        )
        return HistGradientBoostingClassifier(**cfg).fit(x_tr, y, sample_weight=w).decision_function(x_va)

    if kind == "lgbm_reg":
        m = LGBMClassifier(
            n_estimators=300, learning_rate=0.025, num_leaves=8, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            reg_alpha=1.0, reg_lambda=10.0, verbosity=-1, random_state=42, n_jobs=2,
        )
        m.fit(x_tr, y)
        return m.predict(x_va, raw_score=True)

    if kind == "lgbm_twos":
        w = campaign_twos_weights(tr_rows)
        m = LGBMClassifier(
            n_estimators=300, learning_rate=0.025, num_leaves=8, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            reg_alpha=1.0, reg_lambda=15.0, verbosity=-1, random_state=42, n_jobs=2,
        )
        m.fit(x_tr, y, sample_weight=w)
        return m.predict(x_va, raw_score=True)

    if kind == "lgbm_xendcg":
        order = np.argsort(tr_rows["campaign"].to_numpy(), kind="stable")
        size = tr_rows.iloc[order].groupby("campaign", sort=False).size().tolist()
        m = LGBMRanker(
            objective="rank_xendcg", n_estimators=250, learning_rate=0.025,
            num_leaves=7, min_child_samples=80, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=15.0,
            verbosity=-1, random_state=42, n_jobs=2,
        )
        m.fit(x_tr[order], y[order], group=size)
        return m.predict(x_va)

    if kind in ("pairwise_c012", "pairwise_c005"):
        c_val = 0.012 if kind == "pairwise_c012" else 0.005
        z_tr = cdf_transform(x_tr, x_tr)
        z_va = cdf_transform(x_tr, x_va)
        rng = np.random.default_rng(42)
        diffs = []
        for _, grp in tr_rows.reset_index(drop=True).groupby("campaign"):
            pos = grp.index[grp.label == 1].to_numpy()
            neg = grp.index[grp.label == 0].to_numpy()
            if len(pos) and len(neg):
                count = max(1, int(0.25 * len(pos) * len(neg)))
                diffs.append(z_tr[rng.choice(pos, count)] - z_tr[rng.choice(neg, count)])
        diff = np.vstack(diffs)
        yy = rng.integers(0, 2, len(diff))
        diff[yy == 0] *= -1
        m = LogisticRegression(C=c_val, fit_intercept=False, max_iter=300)
        m.fit(diff, yy)
        return m.decision_function(z_va)

    raise ValueError(f"Unknown model kind: {kind}")


def run_cv(kind: str, X: np.ndarray, rows: pd.DataFrame, fold_splits: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    oof = np.empty(len(rows), dtype=np.float64)
    for i, j in fold_splits:
        oof[j] = fit_predict_model(kind, X[i], X[j], rows.iloc[i])
    return oof


def run(data: Path, work: Path) -> None:
    v3_dir = work / "v3"
    pairs = pd.read_csv(data / "pairs.csv", keep_default_na=False,
                        usecols=["pair", "person", "campaign", "split", "label"])
    pairs["label"] = pd.to_numeric(pairs["label"], errors="coerce")
    # Strictly discard val & test labels for train-only CV selection!
    pairs.loc[pairs["split"] != "train", "label"] = np.nan

    f_base = pd.read_parquet(work / "features.parquet").set_index("pair").loc[pairs["pair"]].reset_index(drop=True)
    f_v3 = pd.read_parquet(v3_dir / "features_v3.parquet").set_index("pair").loc[pairs["pair"]].reset_index(drop=True)
    all_x = pd.concat([f_base, f_v3], axis=1)

    train_idx = np.flatnonzero(pairs["split"].eq("train"))
    train_rows = pairs.iloc[train_idx].reset_index(drop=True)
    X_train_df = all_x.iloc[train_idx].reset_index(drop=True)

    # Load exact saved person folds
    folds_df = pd.read_parquet(v3_dir / "folds.parquet")
    assert (folds_df["pair"].to_numpy() == train_rows["pair"].to_numpy()).all()
    fold_ids = folds_df["fold"].to_numpy()
    fold_splits = [
        (np.flatnonzero(fold_ids != f), np.flatnonzero(fold_ids == f))
        for f in range(5)
    ]
    lco_splits = list(GroupKFold(5).split(train_rows, groups=train_rows["campaign"]))

    # Load Stage 1 reference OOFs for paired bootstrap
    ref_npz = np.load(v3_dir / "diag_oof.npz")
    ref_hist = ref_npz["official_hist"]
    ref_blend = ref_npz["equal_logit_blend"]

    # Univariate audit of new v3 features (train only)
    y_tr = train_rows["label"].to_numpy()
    c_tr = train_rows["campaign"].to_numpy()
    new_univar = []
    for col in f_v3.columns:
        vals = X_train_df[col].to_numpy(dtype=float)
        mask = np.isfinite(vals)
        cov = float(mask.mean())
        if mask.sum() < 100 or np.nanstd(vals) == 0:
            continue
        fill = np.where(mask, vals, np.nanmedian(vals))
        auc_all = within_campaign_auc(y_tr, fill, c_tr)
        auc_obs = within_campaign_auc(y_tr[mask], vals[mask], c_tr[mask])
        new_univar.append(dict(
            feature=col, cov=cov, auc_all=float(auc_all), auc_obs=float(auc_obs),
            strength=float(abs(auc_all - 0.5)),
        ))
    new_univar.sort(key=lambda r: r["strength"], reverse=True)

    # Define feature groups cleanly
    cols_official = [c for c in f_base.columns if c.startswith(("base_", "lead_", "activity_", "rel_"))]
    cols_rel2 = [c for c in f_v3.columns if c.startswith("rel2_")]
    cols_graph = [c for c in f_v3.columns if c.startswith("graph_")]
    cols_prof2 = [c for c in f_v3.columns if c.startswith("prof2_")]
    cols_inter = [c for c in f_v3.columns if c.startswith("inter_")]
    cols_campctx = [c for c in f_v3.columns if c.startswith("campctx_")]
    cols_pers_core = [
        c for c in [
            "pers_has_residual", "pers_residual_tokens_log", "pers_template_jaccard_mean",
            "pers_tfidf_cos_profile", "pers_tfidf_cos_posts",
            "pers_rel_z_pers_residual_tokens_log", "pers_rel_z_pers_template_jaccard_mean",
        ] if c in f_v3.columns
    ]
    cols_pers_e5rel = [c for c in f_v3.columns if c.startswith("pers_e5rel_")]

    # Purely relative + channel/missingness indicators (campaign-intercept-free subset)
    cols_rel_only = (
        [c for c in f_base.columns if c.startswith("rel_") or c in (
            "base_has_profile", "base_has_title", "base_first_email",
            "base_first_linkedin_invite", "base_first_linkedin_message",
            "base_email_corporate", "base_email_free", "base_email_none",
            "base_title_senior", "base_title_manager", "base_premium",
        )]
        + cols_rel2
        + [c for c in cols_graph if c.startswith(("graph_rel_", "graph_camp_", "graph_person_is_single", "graph_person_same_ch"))]
        + [c for c in cols_prof2 if c.startswith("prof2_rel_") or c in ("prof2_is_creator", "prof2_has_posts", "prof2_title_overlap_lead")]
        + cols_inter
    )

    feature_sets = {
        "G0_official": cols_official,
        "G1_off_rel2": cols_official + cols_rel2,
        "G2_off_graph": cols_official + cols_graph,
        "G3_off_prof2": cols_official + cols_prof2,
        "G4_off_inter": cols_official + cols_inter,
        "G5_off_campctx": cols_official + cols_campctx,
        "G6_off_pers_core": cols_official + cols_pers_core,
        "G7_off_pers_e5rel": cols_official + cols_pers_e5rel,
        "G8_off_rel2_graph": cols_official + cols_rel2 + cols_graph,
        "G9_off_rel2_graph_prof2": cols_official + cols_rel2 + cols_graph + cols_prof2,
        "G10_off_rel2_graph_prof2_inter": cols_official + cols_rel2 + cols_graph + cols_prof2 + cols_inter,
        "G11_G10_pers_core": cols_official + cols_rel2 + cols_graph + cols_prof2 + cols_inter + cols_pers_core,
        "G12_G10_pers_e5rel": cols_official + cols_rel2 + cols_graph + cols_prof2 + cols_inter + cols_pers_e5rel,
        "G13_rel_only_core": list(dict.fromkeys(cols_rel_only)),
    }

    ablation_records = []
    saved_oofs: dict[str, np.ndarray] = {}

    def eval_trial(tag: str, fset_name: str, model_kind: str, cols: list[str], do_lco: bool = False):
        X = X_train_df[cols].to_numpy(dtype=np.float32)
        oof = run_cv(model_kind, X, train_rows, fold_splits)
        saved_oofs[tag] = oof
        m = measure(train_rows, oof)
        pf = [float(within_campaign_auc(train_rows.iloc[j].label, oof[j], train_rows.iloc[j].campaign))
              for _, j in fold_splits]
        d_off = paired_diff(train_rows, oof, ref_hist)
        d_bl = paired_diff(train_rows, oof, ref_blend)
        rec = dict(
            tag=tag,
            feature_set=fset_name,
            n_features=len(cols),
            model=model_kind,
            cv=m,
            per_fold=pf,
            mean_fold_auc=float(np.mean(pf)),
            diff_vs_official=d_off,
            diff_vs_blend=d_bl,
        )
        if do_lco:
            lco = run_cv(model_kind, X, train_rows, lco_splits)
            rec["lco_5fold"] = measure(train_rows, lco)
        ablation_records.append(rec)
        print(
            f"{tag:42s} n={len(cols):3d} OOF={m['auc']:.5f} (meanF={np.mean(pf):.5f}) "
            f"dOff={d_off['diff']:+.5f} [p={d_off['p_gt0']:.2f}]"
            + (f" LCO={rec['lco_5fold']['auc']:.5f}" if do_lco else ""),
            flush=True,
        )
        return rec

    # Part 1: Feature-group ablation across hist_orig AND hist_reg_a AND lgbm_reg
    print("=== PART 1: FEATURE GROUP ABLATIONS ===", flush=True)
    for fset_name, cols in feature_sets.items():
        eval_trial(f"{fset_name}__hist_orig", fset_name, "hist_orig", cols)
        eval_trial(f"{fset_name}__hist_reg_a", fset_name, "hist_reg_a", cols)

    # Identify top 3 feature sets by best single-model OOF AUC
    best_by_fset = {}
    for rec in ablation_records:
        fn = rec["feature_set"]
        if fn not in best_by_fset or rec["cv"]["auc"] > best_by_fset[fn]["cv"]["auc"]:
            best_by_fset[fn] = rec
    top_fsets = [k for k, _ in sorted(best_by_fset.items(), key=lambda kv: kv[1]["cv"]["auc"], reverse=True)[:3]]
    if "G13_rel_only_core" not in top_fsets:
        top_fsets.append("G13_rel_only_core")

    print("\n=== PART 2: MODEL FAMILY COMPARISON ON TOP FEATURE SETS ===", flush=True)
    print("Top feature sets:", top_fsets, flush=True)
    model_grid = ["hist_reg_b", "hist_shallow", "hist_twos", "lgbm_reg", "lgbm_twos", "lgbm_xendcg", "pairwise_c012", "pairwise_c005"]
    for fset_name in top_fsets:
        cols = feature_sets[fset_name]
        for mkind in model_grid:
            eval_trial(f"{fset_name}__{mkind}", fset_name, mkind, cols, do_lco=(mkind in ("hist_reg_b", "lgbm_reg", "lgbm_twos", "pairwise_c012")))

    # Also compute LCO on the top hist_reg_a / hist_orig runs for top_fsets
    for fset_name in top_fsets:
        cols = feature_sets[fset_name]
        X = X_train_df[cols].to_numpy(dtype=np.float32)
        for mkind in ("hist_orig", "hist_reg_a"):
            tag = f"{fset_name}__{mkind}"
            lco = run_cv(mkind, X, train_rows, lco_splits)
            for rec in ablation_records:
                if rec["tag"] == tag:
                    rec["lco_5fold"] = measure(train_rows, lco)

    # Part 3: Clean pre-registered blends of top diverse families on the best feature set
    print("\n=== PART 3: DIVERSE BLENDS ===", flush=True)
    blend_records = []
    for fset_name in top_fsets[:2]:
        cands = {
            m: saved_oofs[f"{fset_name}__{m}"]
            for m in ["hist_orig", "hist_reg_a", "hist_reg_b", "hist_twos", "lgbm_reg", "lgbm_twos", "lgbm_xendcg", "pairwise_c012", "pairwise_c005"]
            if f"{fset_name}__{m}" in saved_oofs
        }
        best_hist = max(["hist_orig", "hist_reg_a", "hist_reg_b", "hist_twos"], key=lambda m: within_campaign_auc(y_tr, cands[m], c_tr))
        best_lgbm = max(["lgbm_reg", "lgbm_twos", "lgbm_xendcg"], key=lambda m: within_campaign_auc(y_tr, cands[m], c_tr))
        best_pair = max(["pairwise_c012", "pairwise_c005"], key=lambda m: within_campaign_auc(y_tr, cands[m], c_tr))

        blend_specs = [
            (f"blend_{fset_name}_eq_hist_lgbm", [(best_hist, 0.5), (best_lgbm, 0.5)]),
            (f"blend_{fset_name}_eq_hist_pair", [(best_hist, 0.5), (best_pair, 0.5)]),
            (f"blend_{fset_name}_eq_lgbm_pair", [(best_lgbm, 0.5), (best_pair, 0.5)]),
            (f"blend_{fset_name}_eq3_hist_lgbm_pair", [(best_hist, 1/3), (best_lgbm, 1/3), (best_pair, 1/3)]),
            (f"blend_{fset_name}_w_40_40_20", [(best_hist, 0.4), (best_lgbm, 0.4), (best_pair, 0.2)]),
        ]
        for bname, comps in blend_specs:
            score = sum(w * scale(cands[m]) for m, w in comps)
            saved_oofs[bname] = score
            m = measure(train_rows, score)
            pf = [float(within_campaign_auc(train_rows.iloc[j].label, score[j], train_rows.iloc[j].campaign))
                  for _, j in fold_splits]
            d_off = paired_diff(train_rows, score, ref_hist)
            d_bl = paired_diff(train_rows, score, ref_blend)
            rec = dict(
                tag=bname, feature_set=fset_name, components=comps,
                cv=m, per_fold=pf, mean_fold_auc=float(np.mean(pf)),
                diff_vs_official=d_off, diff_vs_blend=d_bl,
            )
            blend_records.append(rec)
            print(
                f"{bname:42s} OOF={m['auc']:.5f} (meanF={np.mean(pf):.5f}) "
                f"dOff={d_off['diff']:+.5f} [p={d_off['p_gt0']:.2f}]",
                flush=True,
            )

    np.savez(v3_dir / "exp_round1_oof.npz", pair=train_rows["pair"].to_numpy(dtype=str), **saved_oofs)
    report = dict(
        reference=dict(
            official_hist=measure(train_rows, ref_hist),
            equal_logit_blend=measure(train_rows, ref_blend),
        ),
        top30_new_univariate=new_univar[:30],
        feature_set_sizes={k: len(v) for k, v in feature_sets.items()},
        ablations=ablation_records,
        blends=blend_records,
        top_single=max(ablation_records, key=lambda r: r["cv"]["auc"]),
        top_blend=max(blend_records, key=lambda r: r["cv"]["auc"]) if blend_records else None,
    )
    save_json(v3_dir / "exp_round1.json", report)
    print("\n=== DONE ROUND 1 ===", flush=True)
    print("TOP SINGLE:", report["top_single"]["tag"], round(report["top_single"]["cv"]["auc"], 5), flush=True)
    if report["top_blend"]:
        print("TOP BLEND:", report["top_blend"]["tag"], round(report["top_blend"]["cv"]["auc"], 5), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    with threadpool_limits(limits=min(4, os.cpu_count() or 2)):
        run(args.data, args.work)
