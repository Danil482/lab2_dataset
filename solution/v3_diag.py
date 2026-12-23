"""Stage 1 v3 diagnostics: reproduce OOF, decompose errors, audit template/sequence schema.

Strictly aggregate numeric/structural outputs only. Never prints or saves any release text.
Test labels are discarded before any computation.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import pyarrow
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from baseline import SETTINGS
from kairos_outreach.data import load_campaigns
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


def git_head(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True
        ).strip()
    except Exception:
        return "unknown"


def measure(rows: pd.DataFrame, score: np.ndarray) -> dict:
    auc, lo, hi, n = within_campaign_auc_ci(rows.label, score, rows.campaign)
    return dict(auc=float(auc), ci95=[float(lo), float(hi)], campaigns=int(n))


def paired_bootstrap_diff(
    rows: pd.DataFrame,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Paired campaign bootstrap for AUC(score_a) - AUC(score_b) on identical campaign draws."""
    ga = campaign_counts(rows.label, score_a, rows.campaign)
    gb = campaign_counts(rows.label, score_b, rows.campaign).reindex(ga.index)
    conc_a = ga["concordant"].to_numpy()
    conc_b = gb["concordant"].to_numpy()
    twos = ga["twos"].to_numpy()
    diff_point = float((conc_a.sum() - conc_b.sum()) / twos.sum())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ga), size=(n_boot, len(ga)))
    twos_d = twos[draws].sum(axis=1)
    boot_diff = (conc_a[draws].sum(axis=1) - conc_b[draws].sum(axis=1)) / twos_d
    lo, hi = np.percentile(boot_diff, [2.5, 97.5])
    p_gt0 = float(np.mean(boot_diff > 0))
    return dict(
        diff=diff_point,
        ci95=[float(lo), float(hi)],
        prob_positive=p_gt0,
        campaigns=int(len(ga)),
    )


def pair_rank(x: np.ndarray, rows: pd.DataFrame) -> LogisticRegression:
    rng = np.random.default_rng(42)
    differences = []
    for _, group in rows.reset_index(drop=True).groupby("campaign"):
        pos = group.index[group.label == 1].to_numpy()
        neg = group.index[group.label == 0].to_numpy()
        if len(pos) and len(neg):
            count = max(1, int(0.25 * len(pos) * len(neg)))
            differences.append(x[rng.choice(pos, count)] - x[rng.choice(neg, count)])
    diff = np.vstack(differences)
    y = rng.integers(0, 2, len(diff))
    diff[y == 0] *= -1
    model = LogisticRegression(C=0.012, fit_intercept=False, max_iter=300)
    return model.fit(diff, y)


def cdf_transform(xtrain: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    cols = []
    for name in xtrain:
        observed = np.sort(xtrain[name].dropna().to_numpy())
        v = frame[name].to_numpy()
        rank = np.searchsorted(observed, v) / max(1, len(observed))
        rank[np.isnan(v)] = 0.5
        cols.extend([rank, np.maximum(0.0, rank - 0.5), np.isnan(v)])
    return np.column_stack(cols).astype("float32")


def audit_work_dir(work: Path) -> list[dict]:
    items = []
    for p in sorted(work.rglob("*")):
        rel = p.relative_to(work)
        if len(rel.parts) > 3:
            continue
        if p.is_file():
            st = p.stat()
            items.append(dict(path=str(rel), bytes=int(st.st_size), mtime=int(st.st_mtime)))
    return items


def subgroup_decomposition(
    rows: pd.DataFrame,
    scores: dict[str, np.ndarray],
    group_series: pd.Series,
    min_pos: int = 10,
    min_twos: int = 200,
) -> list[dict]:
    """Decompose pooled within-campaign AUC by a row attribute.

    Reports:
      - within_group_*: comparisons where BOTH replier and non-replier belong to the group.
      - replier_group_*: ALL campaign comparisons where the replier belongs to the group
        (these sum across all groups to 100% of total pooled twos and concordant mass).
    """
    y = rows["label"].to_numpy(dtype=int)
    camp = rows["campaign"].to_numpy()
    grp = group_series.astype(str).to_numpy()

    # Precompute total twos
    g_tot = campaign_counts(y, scores["official_hist"], camp)
    total_twos = float(g_tot["twos"].sum())

    # Exact replier-partitioned concordant counts per model
    camp_to_idx: dict[str, np.ndarray] = {}
    for idx, c in enumerate(camp):
        camp_to_idx.setdefault(c, []).append(idx)
    camp_to_idx = {c: np.asarray(v, dtype=int) for c, v in camp_to_idx.items()}

    replier_twos: Counter = Counter()
    replier_conc: dict[str, Counter] = {m: Counter() for m in scores}
    for c, idxs in camp_to_idx.items():
        yc = y[idxs]
        pos_i = idxs[yc == 1]
        neg_i = idxs[yc == 0]
        if len(pos_i) == 0 or len(neg_i) == 0:
            continue
        n_neg = len(neg_i)
        for pi in pos_i:
            replier_twos[grp[pi]] += n_neg
        for m, sc in scores.items():
            neg_s = sc[neg_i]
            pos_s = sc[pos_i]
            # Vectorized pairwise comparison against all negs in campaign
            gt = (pos_s[:, None] > neg_s[None, :]).sum(axis=1)
            eq = (pos_s[:, None] == neg_s[None, :]).sum(axis=1)
            conc_each = gt + 0.5 * eq
            for pi, ce in zip(pos_i, conc_each):
                replier_conc[m][grp[pi]] += float(ce)

    out = []
    for val in pd.unique(grp):
        mask = grp == val
        n_rows = int(mask.sum())
        n_pos = int(y[mask].sum())
        r_twos = int(replier_twos[val])
        rec = dict(
            group=str(val),
            n_rows=n_rows,
            n_pos=n_pos,
            pos_rate=float(n_pos / max(1, n_rows)),
            replier_twos=r_twos,
            share_of_total_twos=float(r_twos / max(1.0, total_twos)),
        )
        # Replier-attributed pooled AUC & contribution
        if r_twos >= min_twos and n_pos >= min_pos:
            for m in scores:
                auc_r = replier_conc[m][val] / r_twos
                rec[f"replier_auc_{m}"] = float(auc_r)
                rec[f"pooled_contrib_{m}"] = float(replier_conc[m][val] / total_twos)
        # Within-group AUC (both replier and non-replier in group)
        sub_rows = rows.loc[mask]
        g_sub = campaign_counts(sub_rows.label, scores["official_hist"][mask], sub_rows.campaign)
        w_twos = int(g_sub["twos"].sum()) if len(g_sub) else 0
        rec["within_twos"] = w_twos
        rec["within_campaigns"] = int(len(g_sub))
        if w_twos >= min_twos and n_pos >= min_pos:
            for m, sc in scores.items():
                rec[f"within_auc_{m}"] = float(
                    within_campaign_auc(sub_rows.label, sc[mask], sub_rows.campaign)
                )
        out.append(rec)
    out.sort(key=lambda r: r["replier_twos"], reverse=True)
    return out


def audit_campaigns_and_sequences(data: Path, pairs: pd.DataFrame, x_feat: pd.DataFrame) -> dict:
    """Inspect structural schema and template coverage WITHOUT printing or saving any text."""
    report: dict = {}

    # 1. Existing msg_template_overlap coverage
    if "msg_template_overlap" in x_feat.columns:
        col = x_feat["msg_template_overlap"]
        non_na = int(col.notna().sum())
        report["existing_msg_template_overlap"] = dict(
            total=int(len(col)),
            non_null=non_na,
            coverage=float(non_na / len(col)),
            mean=float(col.mean()) if non_na else None,
            std=float(col.std()) if non_na else None,
            min=float(col.min()) if non_na else None,
            max=float(col.max()) if non_na else None,
        )

    # 2. Campaign JSON schema audit (keys & types only)
    plans = load_campaigns(data)
    step_key_counts: Counter = Counter()
    step_val_types: dict[str, Counter] = {}
    step_id_patterns: Counter = Counter()
    template_counts_per_step = []
    camp_step_lookup: dict[str, dict[tuple, list[str]]] = {}
    camp_step_by_num: dict[str, dict[str, list[str]]] = {}

    for cname, steps in plans.items():
        camp_step_lookup[cname] = {}
        camp_step_by_num[cname] = {}
        for i, st in enumerate(steps):
            for k, v in st.items():
                step_key_counts[k] += 1
                step_val_types.setdefault(k, Counter())[type(v).__name__] += 1
            step_id = str(st.get("step", i))
            ch = str(st.get("channel", ""))
            br = str(st.get("branch", ""))
            step_id_patterns[f"has_step={('step' in st)},ch={ch},br={bool(br)}"] += 1

            # Extract candidate template strings from any plausible key (without storing text)
            tmpls: list[str] = []
            for key in ("text", "template", "subject"):
                val = st.get(key)
                if isinstance(val, str) and val.strip():
                    tmpls.append(val)
            for key in ("templates", "variants", "messages"):
                val = st.get(key)
                if isinstance(val, list):
                    for item in val:
                        if isinstance(item, str) and item.strip():
                            tmpls.append(item)
                        elif isinstance(item, dict):
                            for sk in ("subject", "text", "template", "body"):
                                sv = item.get(sk)
                                if isinstance(sv, str) and sv.strip():
                                    tmpls.append(sv)
            template_counts_per_step.append(len(tmpls))
            camp_step_lookup[cname].setdefault((step_id, ch, br), []).extend(tmpls)
            camp_step_by_num[cname].setdefault(step_id, []).extend(tmpls)

    report["campaign_json_schema"] = dict(
        n_campaigns=int(len(plans)),
        total_plan_steps=int(sum(len(s) for s in plans.values())),
        step_key_counts=dict(step_key_counts),
        step_val_types={k: dict(v) for k, v in step_val_types.items()},
        steps_with_extracted_templates=int(sum(c > 0 for c in template_counts_per_step)),
        mean_templates_per_step=float(np.mean(template_counts_per_step)) if template_counts_per_step else 0.0,
    )

    # 3. Sequences schema & step matching + personalized residual coverage (numeric stats only)
    seq_path = data / "sequences.jsonl"
    if not seq_path.exists():
        report["sequences_present"] = False
        return report

    camp_by_pair = pairs.set_index("pair")["campaign"].to_dict()
    seq_step_keys: Counter = Counter()
    total_seq_steps = 0
    matched_exact = 0
    matched_step_only = 0
    matched_with_tmpl = 0
    tag_re = re.compile(r"⟨[A-Z0-9_]+⟩")
    word_re = re.compile(r"\w+", re.UNICODE)

    # First pass: collect campaign+step token frequencies to measure empirical template removal
    step_doc_count: Counter = Counter()
    step_token_df: dict[tuple[str, str], Counter] = {}
    pair_step_tokens: list[tuple[str, str, str, set[str], int]] = []

    with seq_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            pair = rec["pair"]
            cname = camp_by_pair.get(pair, "")
            for i, st in enumerate(rec["steps"]):
                total_seq_steps += 1
                for k in st.keys():
                    seq_step_keys[k] += 1
                step_id = str(st.get("step", i))
                ch = str(st.get("channel", ""))
                br = str(st.get("branch", ""))
                if (step_id, ch, br) in camp_step_lookup.get(cname, {}):
                    matched_exact += 1
                    if camp_step_lookup[cname][(step_id, ch, br)]:
                        matched_with_tmpl += 1
                elif step_id in camp_step_by_num.get(cname, {}):
                    matched_step_only += 1
                    if camp_step_by_num[cname][step_id]:
                        matched_with_tmpl += 1

                raw = ((st.get("subject") or "") + " " + (st.get("text") or ""))
                n_tags = len(tag_re.findall(raw))
                cleaned = tag_re.sub(" ", raw).lower()
                toks = set(word_re.findall(cleaned))
                key = (cname, f"{step_id}|{ch}|{br}")
                step_doc_count[key] += 1
                df_c = step_token_df.setdefault(key, Counter())
                for t in toks:
                    df_c[t] += 1
                pair_step_tokens.append((pair, cname, f"{step_id}|{ch}|{br}", toks, n_tags))

    # Compute empirical non-template residual token counts (tokens appearing in <50% of pairs for that campaign+step)
    pair_resid_tokens: Counter = Counter()
    pair_total_tokens: Counter = Counter()
    pair_has_resid_step: Counter = Counter()
    for pair, cname, skey, toks, _ in pair_step_tokens:
        key = (cname, skey)
        n_docs = step_doc_count[key]
        df_c = step_token_df[key]
        if n_docs >= 5:
            resid = [t for t in toks if df_c[t] / n_docs < 0.5]
        else:
            resid = list(toks)
        pair_resid_tokens[pair] += len(resid)
        pair_total_tokens[pair] += len(toks)
        if len(resid) >= 3:
            pair_has_resid_step[pair] += 1

    n_pairs = len(pairs)
    resid_arr = np.array([pair_resid_tokens.get(p, 0) for p in pairs["pair"]], dtype=float)
    tot_arr = np.array([pair_total_tokens.get(p, 0) for p in pairs["pair"]], dtype=float)
    ratio_arr = resid_arr / np.maximum(1.0, tot_arr)
    report["sequences_audit"] = dict(
        total_seq_steps=int(total_seq_steps),
        seq_step_keys=dict(seq_step_keys),
        matched_exact_step_ch_br=int(matched_exact),
        matched_step_id_only=int(matched_step_only),
        matched_with_nonempty_plan_template=int(matched_with_tmpl),
        pairs_with_any_residual_tokens=int((resid_arr > 0).sum()),
        pairs_with_ge3_residual_tokens=int((resid_arr >= 3).sum()),
        pairs_with_ge10_residual_tokens=int((resid_arr >= 10).sum()),
        residual_tokens_quantiles={
            str(q): float(np.quantile(resid_arr, q)) for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.99)
        },
        residual_ratio_quantiles={
            str(q): float(np.quantile(ratio_arr, q)) for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.99)
        },
        n_pairs=int(n_pairs),
    )
    return report


def univariate_feature_aucs(rows: pd.DataFrame, x_all: pd.DataFrame, train_idx: np.ndarray) -> list[dict]:
    """Within-campaign univariate AUC (and direction) for every cached feature on train."""
    y = rows["label"].to_numpy()
    c = rows["campaign"].to_numpy()
    out = []
    sub = x_all.iloc[train_idx]
    for col in sub.columns:
        vals = sub[col].to_numpy(dtype=float)
        non_na = int(np.isfinite(vals).sum())
        cov = float(non_na / len(vals))
        if non_na < 100 or np.nanstd(vals) == 0:
            out.append(dict(feature=col, coverage=cov, auc_raw=None, auc_abs=None))
            continue
        # Rank on non-missing only, plus fill-median AUC on all rows
        fill = np.where(np.isfinite(vals), vals, np.nanmedian(vals))
        auc_all = within_campaign_auc(y, fill, c)
        mask = np.isfinite(vals)
        auc_obs = within_campaign_auc(y[mask], vals[mask], c[mask]) if mask.sum() > 100 else float("nan")
        out.append(dict(
            feature=col,
            coverage=cov,
            auc_all=float(auc_all) if np.isfinite(auc_all) else None,
            auc_obs=float(auc_obs) if np.isfinite(auc_obs) else None,
            strength=float(abs(auc_all - 0.5)) if np.isfinite(auc_all) else 0.0,
        ))
    out.sort(key=lambda r: r.get("strength") or 0.0, reverse=True)
    return out


def run(data: Path, work: Path) -> None:
    v3_dir = work / "v3"
    v3_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = Path(__file__).resolve().parent.parent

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

    pairs = pd.read_csv(
        data / "pairs.csv",
        keep_default_na=False,
        usecols=[
            "pair", "person", "campaign", "split", "label",
            "first_channel", "first_step", "lead_email",
            "lead_industry", "lead_country", "lead_title",
        ],
    )
    # Discard test labels strictly before any calculation.
    pairs["label"] = pd.to_numeric(pairs["label"], errors="coerce")
    pairs.loc[pairs["split"] == "test", "label"] = np.nan

    feat_raw = pd.read_parquet(work / "features.parquet")
    if feat_raw["pair"].duplicated().any() or set(feat_raw["pair"]) != set(pairs["pair"]):
        raise ValueError("features.parquet keys mismatch pairs.csv")
    x_all = feat_raw.set_index("pair").loc[pairs["pair"]].reset_index(drop=True)

    # Also load E5 cosine if present for univariate audit
    cos_path = work / "e5" / "cosine.parquet"
    if cos_path.exists():
        cos = pd.read_parquet(cos_path).set_index("pair").loc[pairs["pair"]].reset_index(drop=True)
        x_audit = pd.concat([x_all, cos], axis=1)
    else:
        x_audit = x_all

    train_idx = np.flatnonzero(pairs["split"].eq("train"))
    val_idx = np.flatnonzero(pairs["split"].eq("val"))
    train_rows = pairs.iloc[train_idx].reset_index(drop=True)
    val_rows = pairs.iloc[val_idx].reset_index(drop=True)

    # Exact 5-fold GroupKFold by person on train — save fold assignments
    fold_ids = np.full(len(train_rows), -1, dtype=int)
    fold_splits = list(GroupKFold(5).split(train_rows, groups=train_rows["person"]))
    for f_i, (_, j) in enumerate(fold_splits):
        fold_ids[j] = f_i
    folds_df = train_rows[["pair", "person", "campaign"]].assign(fold=fold_ids)
    folds_df.to_parquet(v3_dir / "folds.parquet", index=False)

    base_cols = [c for c in x_all.columns if c.startswith("base_")]
    off_cols = [c for c in x_all.columns if c.startswith(("base_", "lead_", "activity_", "rel_"))]
    x_base = x_all[base_cols]
    x_off = x_all[off_cols]

    # Reproduce OOF for baseline, official_hist, shallow_hist, pairwise_linear, equal_logit_blend
    oof = {
        "baseline": np.empty(len(train_idx), dtype=np.float64),
        "official_hist": np.empty(len(train_idx), dtype=np.float64),
        "official_hist_logit": np.empty(len(train_idx), dtype=np.float64),
        "shallow_hist": np.empty(len(train_idx), dtype=np.float64),
        "pairwise_linear": np.empty(len(train_idx), dtype=np.float64),
        "equal_logit_blend": np.empty(len(train_idx), dtype=np.float64),
    }

    shallow_cfg = dict(
        SETTINGS,
        max_leaf_nodes=6,
        max_iter=220,
        min_samples_leaf=100,
        l2_regularization=3,
        early_stopping=False,
    )

    for f_i, (i, j) in enumerate(fold_splits):
        tr_i, va_i = train_idx[i], train_idx[j]
        y_tr = pairs["label"].iloc[tr_i].to_numpy(dtype=int)

        m_base = HistGradientBoostingClassifier(**SETTINGS).fit(x_base.iloc[tr_i], y_tr)
        oof["baseline"][j] = m_base.predict_proba(x_base.iloc[va_i])[:, 1]

        m_off = HistGradientBoostingClassifier(**SETTINGS).fit(x_off.iloc[tr_i], y_tr)
        oof["official_hist"][j] = m_off.predict_proba(x_off.iloc[va_i])[:, 1]
        oof["official_hist_logit"][j] = m_off.decision_function(x_off.iloc[va_i])

        m_sh = HistGradientBoostingClassifier(**shallow_cfg).fit(x_off.iloc[tr_i], y_tr)
        h = m_sh.decision_function(x_off.iloc[va_i])
        ranker = pair_rank(cdf_transform(x_off.iloc[tr_i], x_off.iloc[tr_i]), pairs.iloc[tr_i])
        t = ranker.decision_function(cdf_transform(x_off.iloc[tr_i], x_off.iloc[va_i]))
        oof["shallow_hist"][j] = h
        oof["pairwise_linear"][j] = t
        oof["equal_logit_blend"][j] = 0.5 * (h + t)

    np.savez(v3_dir / "diag_oof.npz", pair=train_rows["pair"].to_numpy(dtype=str), **oof)

    # Overall CV metrics & per-fold metrics & paired bootstrap
    cv_summary = {name: measure(train_rows, sc) for name, sc in oof.items()}
    per_fold = {}
    for name, sc in oof.items():
        per_fold[name] = [
            float(within_campaign_auc(train_rows.iloc[j].label, sc[j], train_rows.iloc[j].campaign))
            for _, j in fold_splits
        ]
    paired = {
        "official_vs_baseline": paired_bootstrap_diff(train_rows, oof["official_hist"], oof["baseline"]),
        "blend_vs_official": paired_bootstrap_diff(train_rows, oof["equal_logit_blend"], oof["official_hist"]),
        "blend_vs_baseline": paired_bootstrap_diff(train_rows, oof["equal_logit_blend"], oof["baseline"]),
        "shallow_vs_official": paired_bootstrap_diff(train_rows, oof["shallow_hist"], oof["official_hist"]),
        "pairwise_vs_official": paired_bootstrap_diff(train_rows, oof["pairwise_linear"], oof["official_hist"]),
    }

    # Control: 5-fold GroupKFold by CAMPAIGN on train (leave-campaign-group-out)
    lco_oof = {
        "baseline": np.empty(len(train_idx), dtype=np.float64),
        "official_hist": np.empty(len(train_idx), dtype=np.float64),
        "shallow_hist": np.empty(len(train_idx), dtype=np.float64),
        "pairwise_linear": np.empty(len(train_idx), dtype=np.float64),
        "equal_logit_blend": np.empty(len(train_idx), dtype=np.float64),
    }
    for i, j in GroupKFold(5).split(train_rows, groups=train_rows["campaign"]):
        tr_i, va_i = train_idx[i], train_idx[j]
        y_tr = pairs["label"].iloc[tr_i].to_numpy(dtype=int)
        lco_oof["baseline"][j] = HistGradientBoostingClassifier(**SETTINGS).fit(
            x_base.iloc[tr_i], y_tr
        ).predict_proba(x_base.iloc[va_i])[:, 1]
        lco_oof["official_hist"][j] = HistGradientBoostingClassifier(**SETTINGS).fit(
            x_off.iloc[tr_i], y_tr
        ).predict_proba(x_off.iloc[va_i])[:, 1]
        h = HistGradientBoostingClassifier(**shallow_cfg).fit(
            x_off.iloc[tr_i], y_tr
        ).decision_function(x_off.iloc[va_i])
        ranker = pair_rank(cdf_transform(x_off.iloc[tr_i], x_off.iloc[tr_i]), pairs.iloc[tr_i])
        t = ranker.decision_function(cdf_transform(x_off.iloc[tr_i], x_off.iloc[va_i]))
        lco_oof["shallow_hist"][j] = h
        lco_oof["pairwise_linear"][j] = t
        lco_oof["equal_logit_blend"][j] = 0.5 * (h + t)
    lco_summary = {name: measure(train_rows, sc) for name, sc in lco_oof.items()}

    # Val check (reproduce val AUC for official_hist and blend, NEVER test)
    y_train_full = pairs["label"].iloc[train_idx].to_numpy(dtype=int)
    val_scores = {}
    val_scores["baseline"] = HistGradientBoostingClassifier(**SETTINGS).fit(
        x_base.iloc[train_idx], y_train_full
    ).predict_proba(x_base.iloc[val_idx])[:, 1]
    val_scores["official_hist"] = HistGradientBoostingClassifier(**SETTINGS).fit(
        x_off.iloc[train_idx], y_train_full
    ).predict_proba(x_off.iloc[val_idx])[:, 1]
    h_val = HistGradientBoostingClassifier(**shallow_cfg).fit(
        x_off.iloc[train_idx], y_train_full
    ).decision_function(x_off.iloc[val_idx])
    r_full = pair_rank(cdf_transform(x_off.iloc[train_idx], x_off.iloc[train_idx]), pairs.iloc[train_idx])
    t_val = r_full.decision_function(cdf_transform(x_off.iloc[train_idx], x_off.iloc[val_idx]))
    val_scores["equal_logit_blend"] = 0.5 * (h_val + t_val)
    val_summary = {name: measure(val_rows, sc) for name, sc in val_scores.items()}

    # OOF Error Decomposition
    decomp_models = {
        "baseline": oof["baseline"],
        "official_hist": oof["official_hist"],
        "equal_logit_blend": oof["equal_logit_blend"],
    }
    x_tr = x_all.iloc[train_idx].reset_index(drop=True)

    # 1. Per-campaign table (top 25 by twos)
    g_base = campaign_counts(train_rows.label, oof["baseline"], train_rows.campaign)
    g_off = campaign_counts(train_rows.label, oof["official_hist"], train_rows.campaign)
    g_bl = campaign_counts(train_rows.label, oof["equal_logit_blend"], train_rows.campaign)
    total_twos = float(g_off["twos"].sum())
    camp_meta = train_rows.assign(
        has_profile=x_tr["base_has_profile"],
        cpp=x_tr["lead_campaigns_per_person"],
    ).groupby("campaign").agg(
        main_channel=("first_channel", lambda s: s.value_counts().index[0]),
        n_channels=("first_channel", "nunique"),
        profile_rate=("has_profile", "mean"),
        mean_cpp=("cpp", "mean"),
    )
    camp_rows = []
    for c in g_off.sort_values("twos", ascending=False).index:
        tw = float(g_off.loc[c, "twos"])
        camp_rows.append(dict(
            campaign=str(c),
            n=int(g_off.loc[c, "n"]),
            pos=int(g_off.loc[c, "pos"]),
            twos=int(tw),
            share_of_twos=float(tw / total_twos),
            auc_baseline=float(g_base.loc[c, "concordant"] / tw),
            auc_official=float(g_off.loc[c, "concordant"] / tw),
            auc_blend=float(g_bl.loc[c, "concordant"] / tw),
            main_channel=str(camp_meta.loc[c, "main_channel"]),
            n_channels=int(camp_meta.loc[c, "n_channels"]),
            profile_rate=float(camp_meta.loc[c, "profile_rate"]),
            mean_cpp=float(camp_meta.loc[c, "mean_cpp"]),
        ))
    # Stability across largest campaigns (top 5, top 10, rest)
    top5_c = set(r["campaign"] for r in camp_rows[:5])
    top10_c = set(r["campaign"] for r in camp_rows[:10])
    size_buckets = pd.Series(
        np.where(
            train_rows["campaign"].isin(top5_c), "top5_campaigns",
            np.where(train_rows["campaign"].isin(top10_c), "rank6_10_campaigns", "other_campaigns"),
        ),
        index=train_rows.index,
    )

    # 2. Contact frequency buckets
    cpp = x_tr["lead_campaigns_per_person"]
    cpp_bucket = pd.cut(
        cpp, bins=[0, 1, 2, 4, 8, 1000], labels=["1", "2", "3-4", "5-8", "9+"]
    ).astype(str)

    # 3. Followers decile (with separate no_profile bucket)
    foll = x_tr["base_followers_log"]
    has_prof = x_tr["base_has_profile"].fillna(0).astype(int)
    foll_bucket = pd.Series("missing_or_no_profile", index=train_rows.index, dtype=object)
    valid_f = (has_prof == 1) & foll.notna()
    if valid_f.sum() > 20:
        dec = pd.qcut(foll[valid_f], q=10, duplicates="drop")
        foll_bucket.loc[valid_f] = [f"d{i+1}:{str(cat)}" for i, cat in zip(dec.cat.codes, dec)]

    # 4. Profile presence
    prof_bucket = np.where(has_prof == 1, "has_profile=1", "has_profile=0")

    decomposition = dict(
        by_campaign_top25=camp_rows[:25],
        by_campaign_size=subgroup_decomposition(train_rows, decomp_models, size_buckets),
        by_first_channel=subgroup_decomposition(train_rows, decomp_models, train_rows["first_channel"]),
        by_has_profile=subgroup_decomposition(train_rows, decomp_models, pd.Series(prof_bucket)),
        by_contact_freq=subgroup_decomposition(train_rows, decomp_models, cpp_bucket),
        by_followers_decile=subgroup_decomposition(train_rows, decomp_models, foll_bucket),
    )

    # Check model_refined.csv vs refine_cv_results.json if present
    refined_check = dict(exists=(work / "model_refined.csv").exists())
    if refined_check["exists"]:
        ref_df = pd.read_csv(work / "model_refined.csv")
        joined = pairs.merge(ref_df, on="pair", how="inner")
        val_j = joined[joined["split"] == "val"]
        refined_check["rows"] = int(len(ref_df))
        refined_check["val_rows"] = int(len(val_j))
        refined_check["test_rows"] = int((joined["split"] == "test").sum())
        refined_check["val_auc"] = measure(val_j, val_j["score"].to_numpy()) if len(val_j) else None

    # Univariate feature audit & template/sequence schema audit
    univar = univariate_feature_aucs(train_rows, x_audit, train_idx)
    tmpl_audit = audit_campaigns_and_sequences(data, pairs, x_all)

    report = dict(
        env=env,
        work_files=audit_work_dir(work),
        refined_csv_check=refined_check,
        train_shape=dict(
            rows=int(len(train_rows)),
            people=int(train_rows["person"].nunique()),
            positives=int(train_rows["label"].sum()),
            campaigns_total=int(train_rows["campaign"].nunique()),
            base_features=len(base_cols),
            official_features=len(off_cols),
            all_cached_features=int(x_all.shape[1]),
        ),
        cv_person_5fold=cv_summary,
        per_fold_auc=per_fold,
        paired_bootstrap=paired,
        cv_campaign_5fold_lco=lco_summary,
        val_reproduced=val_summary,
        error_decomposition=decomposition,
        top25_univariate_features=univar[:25],
        bottom10_or_empty_features=[u for u in univar if u.get("coverage", 1.0) < 0.05 or u.get("auc_all") is None][:20],
        template_and_sequence_audit=tmpl_audit,
    )

    save_json(v3_dir / "diag_report.json", report)
    # Compact console summary (no release texts!)
    summary = dict(
        env=env,
        cv={k: round(v["auc"], 5) for k, v in cv_summary.items()},
        per_fold={k: [round(x, 4) for x in v] for k, v in per_fold.items()},
        paired_bootstrap={k: dict(diff=round(v["diff"], 5), ci95=[round(x, 5) for x in v["ci95"]], p_gt0=round(v["prob_positive"], 3))
                          for k, v in paired.items()},
        lco_5fold={k: round(v["auc"], 5) for k, v in lco_summary.items()},
        val={k: round(v["auc"], 5) for k, v in val_summary.items()},
        refined_csv_check=refined_check,
        existing_template_overlap=tmpl_audit.get("existing_msg_template_overlap"),
        campaign_schema=tmpl_audit.get("campaign_json_schema"),
        sequences_audit=tmpl_audit.get("sequences_audit"),
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.data, args.work)
