"""Round 2 v3 experiments: clean feature combinations, seed-averaged twos-weighted models,
diverse blends, inductive-vs-transductive audit, and champion error decomposition.

Strictly train-only CV (same 5-fold GroupKFold by person from v3/folds.parquet).
Val and test labels are NEVER accessed here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", message="X does not have valid feature names")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kairos_outreach.metric import campaign_counts, within_campaign_auc, within_campaign_auc_ci


SEEDS = (42, 1042, 2042)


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
    y = rows["label"].to_numpy(dtype=int)
    grp = rows.groupby("campaign")["label"]
    n = grp.transform("size").to_numpy(dtype=np.float64)
    pos = grp.transform("sum").to_numpy(dtype=np.float64)
    neg = n - pos
    w = np.where(y == 1, neg, pos)
    w = np.where((pos > 0) & (neg > 0), w, 0.0)
    mean_w = w[w > 0].mean() if np.any(w > 0) else 1.0
    return w / max(mean_w, 1e-12)


def cdf_transform(xtrain: np.ndarray, xtarget: np.ndarray) -> np.ndarray:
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


def fit_predict_model(kind: str, x_tr: np.ndarray, x_va: np.ndarray,
                      tr_rows: pd.DataFrame, seeds: tuple[int, ...] = SEEDS) -> np.ndarray:
    y = tr_rows["label"].to_numpy(dtype=int)

    if kind == "hist_twos_a":
        w = campaign_twos_weights(tr_rows)
        preds = []
        for s in seeds:
            m = HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.025, max_leaf_nodes=7, min_samples_leaf=80,
                l2_regularization=8.0, max_features=0.7, early_stopping=False, random_state=s,
            )
            m.fit(x_tr, y, sample_weight=w)
            preds.append(m.decision_function(x_va))
        return np.mean(preds, axis=0)

    if kind == "hist_twos_b":
        w = campaign_twos_weights(tr_rows)
        preds = []
        for s in seeds:
            m = HistGradientBoostingClassifier(
                max_iter=350, learning_rate=0.02, max_leaf_nodes=9, min_samples_leaf=100,
                l2_regularization=15.0, max_features=0.5, early_stopping=False, random_state=s,
            )
            m.fit(x_tr, y, sample_weight=w)
            preds.append(m.decision_function(x_va))
        return np.mean(preds, axis=0)

    if kind == "hist_reg_b":
        preds = []
        for s in seeds:
            m = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.02, max_leaf_nodes=10, min_samples_leaf=100,
                l2_regularization=10.0, max_features=0.6, early_stopping=False, random_state=s,
            )
            m.fit(x_tr, y)
            preds.append(m.decision_function(x_va))
        return np.mean(preds, axis=0)

    if kind == "lgbm_twos_a":
        w = campaign_twos_weights(tr_rows)
        preds = []
        for s in seeds:
            m = LGBMClassifier(
                n_estimators=300, learning_rate=0.025, num_leaves=8, min_child_samples=80,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                reg_alpha=1.0, reg_lambda=15.0, verbosity=-1, random_state=s, n_jobs=2,
            )
            m.fit(x_tr, y, sample_weight=w)
            preds.append(m.predict(x_va, raw_score=True))
        return np.mean(preds, axis=0)

    if kind == "lgbm_twos_b":
        w = campaign_twos_weights(tr_rows)
        preds = []
        for s in seeds:
            m = LGBMClassifier(
                n_estimators=400, learning_rate=0.02, num_leaves=6, min_child_samples=100,
                subsample=0.75, subsample_freq=1, colsample_bytree=0.4,
                reg_alpha=2.0, reg_lambda=25.0, verbosity=-1, random_state=s, n_jobs=2,
            )
            m.fit(x_tr, y, sample_weight=w)
            preds.append(m.predict(x_va, raw_score=True))
        return np.mean(preds, axis=0)

    if kind in ("pairwise_c002", "pairwise_c005"):
        c_val = 0.002 if kind == "pairwise_c002" else 0.005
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

    raise ValueError(kind)


def run_cv(kind: str, X: np.ndarray, rows: pd.DataFrame, splits: list[tuple[np.ndarray, np.ndarray]],
           seeds: tuple[int, ...] = SEEDS) -> np.ndarray:
    oof = np.empty(len(rows), dtype=np.float64)
    for i, j in splits:
        oof[j] = fit_predict_model(kind, X[i], X[j], rows.iloc[i], seeds=seeds)
    return oof


def inductive_graph_sanity_check(
    pairs_tr: pd.DataFrame,
    f_base_tr: pd.DataFrame,
    fold_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    """Recompute key bipartite overlap & campaign-relative features strictly from fold-train people only.

    Verifies that the CV jump is NOT an artifact of using held-out unlabeled people in campaign stats.
    """
    camp_list = sorted(pairs_tr["campaign"].unique())
    camp_to_id = {c: i for i, c in enumerate(camp_list)}
    n_camps = len(camp_list)

    base_only_cols = [c for c in f_base_tr.columns if c.startswith(("base_", "activity_"))]
    rel_src_cols = [
        "base_followers_log", "base_headline_len", "base_summary_len", "base_n_own_posts",
        "base_reactions_log_mean", "base_title_len", "base_n_skills", "base_n_positions",
        "activity_own_share", "activity_latest_post_epoch_days",
    ]

    def build_fold_mats(tr_i: np.ndarray, va_i: np.ndarray):
        tr_p = pairs_tr.iloc[tr_i].reset_index(drop=True)
        va_p = pairs_tr.iloc[va_i].reset_index(drop=True)
        tr_x = f_base_tr.iloc[tr_i].reset_index(drop=True)
        va_x = f_base_tr.iloc[va_i].reset_index(drop=True)

        # Fit campaign overlap matrix W_cond & W_jacc ONLY on tr_p people
        p_codes, _ = pd.factorize(tr_p["person"])
        c_codes = tr_p["campaign"].map(camp_to_id).to_numpy()
        A = sparse.csr_matrix(
            (np.ones(len(tr_p), dtype=np.float32), (p_codes, c_codes)),
            shape=(int(p_codes.max()) + 1, n_camps),
        )
        A.sum_duplicates()
        A.data[:] = 1.0
        c_sizes = np.asarray(A.sum(axis=0)).ravel().astype(np.float64)
        M = (A.T @ A).toarray().astype(np.float64)
        np.fill_diagonal(M, 0.0)
        W_cond = M / np.maximum(c_sizes[:, None], 1.0)
        W_jacc = M / np.maximum(c_sizes[:, None] + c_sizes[None, :] - M, 1.0)
        np.fill_diagonal(W_jacc, 0.0)
        c_log_sz = np.log1p(c_sizes)

        # Fit campaign mean/std of rel_src_cols ONLY on tr_p
        camp_means = tr_x[rel_src_cols].groupby(tr_p["campaign"]).mean()
        camp_stds = tr_x[rel_src_cols].groupby(tr_p["campaign"]).std().replace(0, np.nan)
        # Fit campaign channel/email/industry/country shares ONLY on tr_p
        tr_csize = tr_p.groupby("campaign")["pair"].size()
        share_maps = {}
        for col in ("first_channel", "lead_email", "lead_industry", "lead_country"):
            cnt = tr_p.groupby(["campaign", col]).size()
            share_maps[col] = (cnt / tr_csize).to_dict()

        def featurize(df_p: pd.DataFrame, df_x: pd.DataFrame) -> np.ndarray:
            # Person's own observed campaigns (only known for that person!)
            pc_map = df_p.groupby("person")["campaign"].apply(lambda s: [camp_to_id[c] for c in s.unique()]).to_dict()
            cpp = np.array([len(pc_map[u]) for u in df_p["person"]], dtype=np.float32)
            co_sum = np.zeros(len(df_p), dtype=np.float32)
            co_mean = np.zeros(len(df_p), dtype=np.float32)
            co_max = np.zeros(len(df_p), dtype=np.float32)
            jacc_mean = np.zeros(len(df_p), dtype=np.float32)
            other_sz = np.full(len(df_p), np.nan, dtype=np.float32)
            for idx_r, row in enumerate(df_p.itertuples(index=False)):
                c = camp_to_id[row.campaign]
                cs = [x for x in pc_map[row.person] if x != c]
                if cs:
                    vals = W_cond[c, cs]
                    jvals = W_jacc[c, cs]
                    co_sum[idx_r] = float(vals.sum())
                    co_mean[idx_r] = float(vals.mean())
                    co_max[idx_r] = float(vals.max())
                    jacc_mean[idx_r] = float(jvals.mean())
                    other_sz[idx_r] = float(c_log_sz[cs].mean())

            parts = [df_x[base_only_cols].to_numpy(dtype=np.float32)]
            parts.append(np.column_stack([cpp, np.log1p(cpp), co_sum, co_mean, co_max, jacc_mean, other_sz]))
            for col in ("first_channel", "lead_email", "lead_industry", "lead_country"):
                smap = share_maps[col]
                arr = np.array([smap.get((c, v), 0.0) for c, v in zip(df_p["campaign"], df_p[col])], dtype=np.float32)
                parts.append(arr[:, None])
            # Relative z-scores using ONLY train-fold campaign mean/std
            z_cols = []
            for col in rel_src_cols:
                m = df_p["campaign"].map(camp_means[col]).to_numpy(dtype=np.float64)
                sd = df_p["campaign"].map(camp_stds[col]).to_numpy(dtype=np.float64)
                z_cols.append(((df_x[col].to_numpy(dtype=np.float64) - m) / sd).astype(np.float32))
            parts.append(np.column_stack(z_cols))
            return np.hstack(parts)

        return featurize(tr_p, tr_x), featurize(va_p, va_x)

    oof_ind = np.empty(len(pairs_tr), dtype=np.float64)
    for i, j in fold_splits:
        x_tr, x_va = build_fold_mats(i, j)
        oof_ind[j] = fit_predict_model("hist_twos_a", x_tr, x_va, pairs_tr.iloc[i], seeds=(42,))
    return dict(inductive_hist_twos_cv=measure(pairs_tr, oof_ind))


def error_decomposition(rows: pd.DataFrame, x_tr: pd.DataFrame, ref_hist: np.ndarray, champ: np.ndarray) -> dict:
    """Compare official_hist vs v3 champion across campaign size, channel, profile, cpp, followers."""
    def sub_table(grp_series: pd.Series) -> list[dict]:
        y = rows["label"].to_numpy(dtype=int)
        camp = rows["campaign"].to_numpy()
        grp = grp_series.astype(str).to_numpy()
        out = []
        for val in pd.unique(grp):
            mask = grp == val
            sub = rows.loc[mask]
            g = campaign_counts(sub.label, champ[mask], sub.campaign)
            w_twos = int(g["twos"].sum()) if len(g) else 0
            if w_twos < 200:
                continue
            out.append(dict(
                group=str(val),
                n_rows=int(mask.sum()),
                n_pos=int(y[mask].sum()),
                within_twos=w_twos,
                within_auc_official=float(within_campaign_auc(sub.label, ref_hist[mask], sub.campaign)),
                within_auc_champion=float(within_campaign_auc(sub.label, champ[mask], sub.campaign)),
                delta=float(
                    within_campaign_auc(sub.label, champ[mask], sub.campaign)
                    - within_campaign_auc(sub.label, ref_hist[mask], sub.campaign)
                ),
            ))
        out.sort(key=lambda r: r["within_twos"], reverse=True)
        return out

    g_off = campaign_counts(rows.label, ref_hist, rows.campaign)
    ordered_c = g_off.sort_values("twos", ascending=False).index.tolist()
    top5 = set(ordered_c[:5])
    top10 = set(ordered_c[:10])
    size_b = pd.Series(
        np.where(rows["campaign"].isin(top5), "top5_campaigns",
                 np.where(rows["campaign"].isin(top10), "rank6_10_campaigns", "other_campaigns")),
        index=rows.index,
    )
    cpp_b = pd.cut(x_tr["lead_campaigns_per_person"], bins=[0, 1, 2, 4, 8, 1000],
                   labels=["1", "2", "3-4", "5-8", "9+"]).astype(str)
    prof_b = pd.Series(np.where(x_tr["base_has_profile"].fillna(0) > 0.5, "has_profile=1", "has_profile=0"), index=rows.index)
    return dict(
        by_campaign_size=sub_table(size_b),
        by_first_channel=sub_table(rows["first_channel"]),
        by_has_profile=sub_table(prof_b),
        by_contact_freq=sub_table(cpp_b),
    )


def run(data: Path, work: Path) -> None:
    v3_dir = work / "v3"
    pairs = pd.read_csv(
        data / "pairs.csv", keep_default_na=False,
        usecols=["pair", "person", "campaign", "split", "label",
                 "first_channel", "lead_email", "lead_industry", "lead_country"],
    )
    pairs["label"] = pd.to_numeric(pairs["label"], errors="coerce")
    # Strictly discard val & test labels!
    pairs.loc[pairs["split"] != "train", "label"] = np.nan

    f_base = pd.read_parquet(work / "features.parquet").set_index("pair").loc[pairs["pair"]].reset_index(drop=True)
    f_v3 = pd.read_parquet(v3_dir / "features_v3.parquet").set_index("pair").loc[pairs["pair"]].reset_index(drop=True)
    all_x = pd.concat([f_base, f_v3], axis=1)

    train_idx = np.flatnonzero(pairs["split"].eq("train"))
    train_rows = pairs.iloc[train_idx].reset_index(drop=True)
    X_train_df = all_x.iloc[train_idx].reset_index(drop=True)
    f_base_tr = f_base.iloc[train_idx].reset_index(drop=True)

    folds_df = pd.read_parquet(v3_dir / "folds.parquet")
    assert (folds_df["pair"].to_numpy() == train_rows["pair"].to_numpy()).all()
    fold_ids = folds_df["fold"].to_numpy()
    fold_splits = [(np.flatnonzero(fold_ids != f), np.flatnonzero(fold_ids == f)) for f in range(5)]
    lco_splits = list(GroupKFold(5).split(train_rows, groups=train_rows["campaign"]))

    ref_npz = np.load(v3_dir / "diag_oof.npz")
    ref_base = ref_npz["baseline"]
    ref_hist = ref_npz["official_hist"]
    ref_blend = ref_npz["equal_logit_blend"]

    # Feature group definitions
    cols_official = [c for c in f_base.columns if c.startswith(("base_", "lead_", "activity_", "rel_"))]
    cols_rel2 = [c for c in f_v3.columns if c.startswith("rel2_")]
    cols_graph = [c for c in f_v3.columns if c.startswith("graph_")]
    cols_prof2 = [c for c in f_v3.columns if c.startswith("prof2_")]
    cols_inter = [c for c in f_v3.columns if c.startswith("inter_")]
    cols_pers2 = [c for c in ("pers_has_residual", "pers_template_jaccard_mean", "pers_tfidf_cos_profile") if c in f_v3.columns]

    cols_rel_clean = list(dict.fromkeys(
        [c for c in f_base.columns if c.startswith("rel_") or c in (
            "base_has_profile", "base_has_title", "base_first_email",
            "base_first_linkedin_invite", "base_first_linkedin_message",
            "base_email_corporate", "base_email_free", "base_email_none",
            "base_title_senior", "base_title_manager", "base_premium",
        )]
        + cols_rel2
        + cols_graph
        + cols_inter
    ))

    feature_sets = {
        "C0_off_graph_inter": cols_official + cols_graph + cols_inter,
        "C1_clean_core": cols_official + cols_rel2 + cols_graph + cols_inter,
        "C2_G10_with_prof2": cols_official + cols_rel2 + cols_graph + cols_prof2 + cols_inter,
        "C3_rel_graph_inter_no_raw": cols_rel_clean,
        "C4_clean_plus_pers2": cols_official + cols_rel2 + cols_graph + cols_inter + cols_pers2,
    }

    trials = []
    oofs: dict[str, np.ndarray] = {}

    def eval_one(tag: str, fset: str, mkind: str, cols: list[str],
                 do_lco: bool = False, seeds: tuple[int, ...] = SEEDS):
        X = X_train_df[cols].to_numpy(dtype=np.float32)
        oof = run_cv(mkind, X, train_rows, fold_splits, seeds=seeds)
        oofs[tag] = oof
        m = measure(train_rows, oof)
        pf = [float(within_campaign_auc(train_rows.iloc[j].label, oof[j], train_rows.iloc[j].campaign))
              for _, j in fold_splits]
        d_off = paired_diff(train_rows, oof, ref_hist)
        d_bl = paired_diff(train_rows, oof, ref_blend)
        rec = dict(
            tag=tag, feature_set=fset, n_features=len(cols), model=mkind, seeds=list(seeds),
            cv=m, per_fold=pf, mean_fold_auc=float(np.mean(pf)),
            diff_vs_official=d_off, diff_vs_blend=d_bl,
        )
        if do_lco:
            lco = run_cv(mkind, X, train_rows, lco_splits, seeds=(42,))
            rec["lco_5fold"] = measure(train_rows, lco)
        trials.append(rec)
        print(
            f"{tag:40s} n={len(cols):3d} OOF={m['auc']:.5f} (meanF={np.mean(pf):.5f}) "
            f"dOff={d_off['diff']:+.5f} [p={d_off['p_gt0']:.2f}]"
            + (f" LCO={rec['lco_5fold']['auc']:.5f}" if do_lco else ""),
            flush=True,
        )
        return rec

    print("=== ROUND 2: CLEAN FEATURE SETS x WINNING MODELS (seed 42 screen) ===", flush=True)
    for fset, cols in feature_sets.items():
        eval_one(f"{fset}__hist_twos_a", fset, "hist_twos_a", cols, do_lco=True, seeds=(42,))
        eval_one(f"{fset}__lgbm_twos_a", fset, "lgbm_twos_a", cols, do_lco=True, seeds=(42,))

    # Pick top 2 feature sets by best single-model OOF
    best_fs = {}
    for t in trials:
        fn = t["feature_set"]
        if fn not in best_fs or t["cv"]["auc"] > best_fs[fn]["cv"]["auc"]:
            best_fs[fn] = t
    top2_fsets = [k for k, _ in sorted(best_fs.items(), key=lambda kv: kv[1]["cv"]["auc"], reverse=True)[:2]]
    print("\nTop 2 clean feature sets (3-seed bagging + diverse families):", top2_fsets, flush=True)

    for fset in top2_fsets:
        cols = feature_sets[fset]
        for mkind in ("hist_twos_a", "hist_twos_b", "hist_reg_b", "lgbm_twos_a", "lgbm_twos_b", "pairwise_c002", "pairwise_c005"):
            tag = f"{fset}__{mkind}_bag3" if not mkind.startswith("pairwise") else f"{fset}__{mkind}"
            eval_one(tag, fset, mkind, cols, do_lco=(mkind in ("hist_twos_b", "lgbm_twos_b", "pairwise_c002")), seeds=SEEDS)

    # Pre-registered clean diverse blends on top 2 feature sets
    print("\n=== ROUND 2: PRE-REGISTERED DIVERSE BLENDS ===", flush=True)
    blends = []
    for fset in top2_fsets:
        def best_of(names):
            return max(names, key=lambda m: within_campaign_auc(train_rows.label, oofs[f"{fset}__{m}"], train_rows.campaign))
        bh = best_of(["hist_twos_a_bag3", "hist_twos_b_bag3"])
        bl = best_of(["lgbm_twos_a_bag3", "lgbm_twos_b_bag3"])
        br = "hist_reg_b_bag3"
        bp = best_of(["pairwise_c002", "pairwise_c005"])

        specs = [
            (f"blend_{fset}_50h_50l", [(bh, 0.50), (bl, 0.50)]),
            (f"blend_{fset}_40h_40l_20r", [(bh, 0.40), (bl, 0.40), (br, 0.20)]),
            (f"blend_{fset}_40h_40l_20p", [(bh, 0.40), (bl, 0.40), (bp, 0.20)]),
            (f"blend_{fset}_35h_35l_15r_15p", [(bh, 0.35), (bl, 0.35), (br, 0.15), (bp, 0.15)]),
            (f"blend_{fset}_40ha_20hb_20la_20lb", [("hist_twos_a_bag3", 0.40), ("hist_twos_b_bag3", 0.20), ("lgbm_twos_a_bag3", 0.20), ("lgbm_twos_b_bag3", 0.20)]),
        ]
        for bname, comps in specs:
            score = sum(w * scale(oofs[f"{fset}__{m}"]) for m, w in comps)
            oofs[bname] = score
            m = measure(train_rows, score)
            pf = [float(within_campaign_auc(train_rows.iloc[j].label, score[j], train_rows.iloc[j].campaign))
                  for _, j in fold_splits]
            d_off = paired_diff(train_rows, score, ref_hist)
            d_bl = paired_diff(train_rows, score, ref_blend)
            d_base = paired_diff(train_rows, score, ref_base)
            rec = dict(
                tag=bname, feature_set=fset, components=comps,
                cv=m, per_fold=pf, mean_fold_auc=float(np.mean(pf)),
                diff_vs_official=d_off, diff_vs_blend=d_bl, diff_vs_baseline=d_base,
            )
            blends.append(rec)
            print(
                f"{bname:40s} OOF={m['auc']:.5f} (meanF={np.mean(pf):.5f}) "
                f"dOff={d_off['diff']:+.5f} [{d_off['ci95'][0]:+.4f},{d_off['ci95'][1]:+.4f}] p={d_off['p_gt0']:.3f}",
                flush=True,
            )

    # Also compute exact 5-fold LCO for the top blend!
    top_single = max(trials, key=lambda r: r["cv"]["auc"])
    top_blend = max(blends, key=lambda r: r["cv"]["auc"])
    champ = top_blend if top_blend["cv"]["auc"] >= top_single["cv"]["auc"] else top_single

    if "components" in champ:
        fset = champ["feature_set"]
        X_ch = X_train_df[feature_sets[fset]].to_numpy(dtype=np.float32)
        lco_parts = [w * scale(run_cv(m.removesuffix("_bag3"), X_ch, train_rows, lco_splits, seeds=(42,))) for m, w in champ["components"]]
        champ["lco_5fold"] = measure(train_rows, sum(lco_parts))
        print(f"Champion LCO 5-fold: {champ['lco_5fold']['auc']:.5f} {champ['lco_5fold']['ci95']}", flush=True)

    # Inductive vs transductive sanity check
    print("\n=== INDUCTIVE GRAPH/RELATIVE SANITY CHECK ===", flush=True)
    ind_check = inductive_graph_sanity_check(train_rows, f_base_tr, fold_splits)
    print(json.dumps(ind_check, indent=2), flush=True)

    # Error decomposition of champion vs official_hist
    decomp = error_decomposition(train_rows, X_train_df, ref_hist, oofs[champ["tag"]])

    np.savez(v3_dir / "exp_round2_oof.npz", pair=train_rows["pair"].to_numpy(dtype=str), **oofs)
    report = dict(
        feature_set_sizes={k: len(v) for k, v in feature_sets.items()},
        feature_set_columns=feature_sets,
        trials=trials,
        blends=blends,
        top_single=top_single,
        top_blend=top_blend,
        champion=champ,
        inductive_sanity_check=ind_check,
        champion_error_decomposition=decomp,
    )
    save_json(v3_dir / "exp_round2.json", report)
    print("\n=== DONE ROUND 2 ===", flush=True)
    print("CHAMPION:", champ["tag"], round(champ["cv"]["auc"], 5), "ci95:", champ["cv"]["ci95"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    with threadpool_limits(limits=min(4, os.cpu_count() or 2)):
        run(args.data, args.work)
