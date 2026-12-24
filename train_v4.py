from __future__ import annotations

import json
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import paired_cosine_distances
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False

from kairos_outreach.data import DATA_DIR, load_sequences, load_campaigns
from kairos_outreach.features import build
from kairos_outreach.metric import within_campaign_auc_ci

OUT_VAL = Path(__file__).resolve().parent / "results" / "predictions" / "improved_v4.csv"
OUT_FULL = Path(__file__).resolve().parent / "results" / "predictions" / "final_v4_trainval.csv"

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{3,}")


def tokenize_clean(text: str) -> set[str]:
    if not text:
        return set()
    cleaned = re.sub(r"⟨[^⟩]+⟩", " ", text.lower())
    return set(TOKEN_RE.findall(cleaned))


def load_authors_text(data_dir: Path, persons: list[str]) -> pd.DataFrame:
    authors_dir = Path(data_dir) / "authors"
    rows = []
    for p in persons:
        fpath = authors_dir / f"{p}.json"
        if not fpath.exists():
            rows.append({
                "person": p,
                "author_text": "",
                "short_profile_text": "",
                "endorsements_sum": np.nan,
                "honors_cnt": np.nan
            })
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            adata = json.load(f)
        positions = adata.get("fullPositions") or adata.get("position") or []
        educations = adata.get("educations") or []
        skills = adata.get("skills") or []
        honors = adata.get("honors") or []

        headline = str(adata.get("headline") or "")
        summary = str(adata.get("summary") or "")
        short_prof = f"{headline}. {summary}".strip()

        parts = [headline, summary]
        for pos in positions:
            parts.append(str(pos.get("title") or ""))
            parts.append(str(pos.get("companyIndustry") or ""))
            parts.append(str(pos.get("description") or ""))
        for edu in educations:
            parts.append(str(edu.get("fieldOfStudy") or ""))
        for sk in skills:
            parts.append(str(sk.get("name") or ""))

        endorsements = sum(s.get("endorsementsCount", 0) or 0 for s in skills)
        rows.append({
            "person": p,
            "author_text": " ".join(x for x in parts if x).strip(),
            "short_profile_text": short_prof[:1000],
            "endorsements_sum": float(endorsements),
            "honors_cnt": float(len(honors))
        })
    return pd.DataFrame(rows)


def load_posts_text(data_dir: Path, persons: list[str]) -> pd.DataFrame:
    posts_dir = Path(data_dir) / "posts"
    rows = []
    for p_id in persons:
        fpath = posts_dir / f"{p_id}.json"
        if not fpath.exists():
            rows.append({
                "person": p_id,
                "posts_text": "",
                "recent_posts_text": "",
                "repost_ratio": np.nan,
                "max_reactions": np.nan
            })
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            raw = json.load(f)
        plist = raw.get("posts", []) if isinstance(raw, dict) else raw
        if not plist:
            rows.append({
                "person": p_id,
                "posts_text": "",
                "recent_posts_text": "",
                "repost_ratio": np.nan,
                "max_reactions": np.nan
            })
            continue

        dated = []
        for it in plist:
            ts = it.get("postedDateTimestamp")
            ts_val = float(ts) if (ts is not None and pd.notna(ts)) else 0.0
            dated.append((ts_val, it))
        dated.sort(key=lambda x: x[0], reverse=True)

        texts, recent_texts, reposts, reactions = [], [], [], []
        for idx, (_, item) in enumerate(dated):
            own = str(item.get("text") or "")
            resh_txt = str((item.get("resharedPost") or {}).get("text") or "")
            art_title = str((item.get("article") or {}).get("title") or "")
            combined = f"{own} {art_title} {resh_txt}".strip()
            texts.append(combined)
            if idx < 3:
                recent_texts.append(combined)
            reposts.append(1.0 if item.get("reposted") else 0.0)
            reactions.append(float(item.get("totalReactionCount") or 0))

        rows.append({
            "person": p_id,
            "posts_text": " ".join(texts),
            "recent_posts_text": " ".join(recent_texts)[:1200],
            "repost_ratio": float(np.mean(reposts)),
            "max_reactions": float(np.max(reactions))
        })
    return pd.DataFrame(rows)


def load_seq_and_camp_features(data_dir: Path) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    sequences_obj = load_sequences(data_dir)
    campaigns_obj = load_campaigns(data_dir)

    camp_templates: dict[str, str] = {}
    camp_first_templates: dict[str, str] = {}

    if isinstance(campaigns_obj, pd.DataFrame):
        for c_id, grp in campaigns_obj.groupby("campaign"):
            grp = grp.sort_values("step") if "step" in grp.columns else grp
            parts = []
            first_t = ""
            for idx, (_, st) in enumerate(grp.iterrows()):
                s_val = st.get("subject_template")
                b_val = st.get("body_template")
                s_str = str(s_val) if pd.notna(s_val) else ""
                b_str = str(b_val) if pd.notna(b_val) else ""
                full_t = f"{s_str} {b_str}".strip()
                if idx == 0:
                    first_t = full_t
                parts.append(full_t)
            camp_templates[c_id] = " ".join(parts).strip()
            camp_first_templates[c_id] = first_t
    else:
        for c_id, c_obj in campaigns_obj.items():
            steps = c_obj.get("steps", []) if isinstance(c_obj, dict) else c_obj
            parts = []
            first_t = ""
            for idx, st in enumerate(steps):
                s_str = str(st.get("subject_template") or "")
                b_str = str(st.get("body_template") or "")
                full_t = f"{s_str} {b_str}".strip()
                if idx == 0:
                    first_t = full_t
                parts.append(full_t)
            camp_templates[c_id] = " ".join(parts).strip()
            camp_first_templates[c_id] = first_t

    rows = []
    if isinstance(sequences_obj, pd.DataFrame):
        for pair_id, grp in sequences_obj.groupby("pair"):
            grp = grp.sort_values("step") if "step" in grp.columns else grp
            texts = []
            first_txt = ""
            has_branch = 0
            total_delay = 0
            for idx, (_, st) in enumerate(grp.iterrows()):
                s_val = st.get("subject")
                b_val = st.get("text")
                subj = str(s_val) if pd.notna(s_val) else ""
                body = str(b_val) if pd.notna(b_val) else ""
                full = f"{subj} {body}".strip()
                if idx == 0:
                    first_txt = full
                texts.append(full)
                if st.get("branch"):
                    has_branch = 1
                d_val = st.get("delay_days")
                total_delay += int(d_val) if pd.notna(d_val) else 0
            joined = " ".join(texts)
            rows.append({
                "pair": pair_id,
                "seq_steps_cnt": len(grp),
                "first_msg_text": first_txt,
                "all_msg_text": joined,
                "quote_tags": joined.count("⟨QUOTE⟩"),
                "org_tags": joined.count("⟨RECIPIENT_ORG⟩"),
                "rec_tags": joined.count("⟨RECIPIENT⟩"),
                "first_msg_len": len(first_txt),
                "avg_msg_len": float(np.mean([len(t) for t in texts])),
                "has_branch": has_branch,
                "total_delay": total_delay
            })
        return pd.DataFrame(rows), camp_templates, camp_first_templates

    for pair_id, seq in sequences_obj.items():
        steps = seq.get("steps", []) if isinstance(seq, dict) else seq
        texts = []
        first_txt = ""
        has_branch = 0
        total_delay = 0
        for idx, st in enumerate(steps):
            subj = str(st.get("subject") or "")
            body = str(st.get("text") or "")
            full = f"{subj} {body}".strip()
            if idx == 0:
                first_txt = full
            texts.append(full)
            if st.get("branch"):
                has_branch = 1
            d_val = st.get("delay_days")
            total_delay += int(d_val) if pd.notna(d_val) else 0
        joined = " ".join(texts)
        rows.append({
            "pair": pair_id,
            "seq_steps_cnt": len(steps),
            "first_msg_text": first_txt,
            "all_msg_text": joined,
            "quote_tags": joined.count("⟨QUOTE⟩"),
            "org_tags": joined.count("⟨RECIPIENT_ORG⟩"),
            "rec_tags": joined.count("⟨RECIPIENT⟩"),
            "first_msg_len": len(first_txt),
            "avg_msg_len": float(np.mean([len(t) for t in texts])) if texts else 0.0,
            "has_branch": has_branch,
            "total_delay": total_delay
        })
    return pd.DataFrame(rows), camp_templates, camp_first_templates


def add_personalization_diff_features(df: pd.DataFrame) -> pd.DataFrame:
    unique_word_cnts = []
    unique_word_ratios = []
    prof_overlap_cnts = []
    prof_overlap_ratios = []

    for row in df.itertuples(index=False):
        msg_tokens = tokenize_clean(getattr(row, "first_msg_text", ""))
        tmpl_tokens = tokenize_clean(getattr(row, "camp_first_template", ""))
        prof_tokens = tokenize_clean(getattr(row, "full_person_text", ""))

        custom_tokens = msg_tokens - tmpl_tokens
        u_cnt = len(custom_tokens)
        u_ratio = u_cnt / max(len(msg_tokens), 1)

        overlap = custom_tokens & prof_tokens
        ov_cnt = len(overlap)
        ov_ratio = ov_cnt / max(u_cnt, 1)

        unique_word_cnts.append(float(u_cnt))
        unique_word_ratios.append(float(u_ratio))
        prof_overlap_cnts.append(float(ov_cnt))
        prof_overlap_ratios.append(float(ov_ratio))

    df["custom_words_cnt"] = unique_word_cnts
    df["custom_words_ratio"] = unique_word_ratios
    df["custom_prof_overlap_cnt"] = prof_overlap_cnts
    df["custom_prof_overlap_ratio"] = prof_overlap_ratios
    return df


def add_cross_campaign_person_features(df: pd.DataFrame) -> pd.DataFrame:
    df["person_total_campaigns"] = df.groupby("person")["campaign"].transform("nunique")
    df["person_mean_seq_steps"] = df.groupby("person")["seq_steps_cnt"].transform("mean")
    df["seq_steps_vs_person_mean"] = df["seq_steps_cnt"] - df["person_mean_seq_steps"]
    df["person_mean_msg_len"] = df.groupby("person")["first_msg_len"].transform("mean")
    df["msg_len_vs_person_mean"] = df["first_msg_len"] - df["person_mean_msg_len"]
    return df


def add_oof_text_predictions(
    df: pd.DataFrame,
    text_col: str,
    out_col: str,
    train_splits: list[str],
    c_val: float = 0.15
) -> pd.DataFrame:
    train_mask = df["split"].isin(train_splits).values
    eval_mask = ~train_mask

    texts = df[text_col].fillna("").astype(str)
    if int((texts.str.len() > 0).sum()) < 20:
        df[out_col] = 0.0
        return df

    try:
        vec = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
        X_all = vec.fit_transform(texts)
    except ValueError:
        df[out_col] = 0.0
        return df

    if X_all.shape[1] == 0:
        df[out_col] = 0.0
        return df

    X_tr = X_all[train_mask]
    y_tr = df.loc[train_mask, "label"].values
    groups_tr = df.loc[train_mask, "person"].values

    oof_preds = np.zeros(train_mask.sum(), dtype=float)
    eval_preds = np.zeros(eval_mask.sum(), dtype=float)

    gkf = GroupKFold(n_splits=5)
    for tr_idx, va_idx in gkf.split(X_tr, y_tr, groups=groups_tr):
        clf = LogisticRegression(C=c_val, max_iter=500, random_state=42)
        clf.fit(X_tr[tr_idx], y_tr[tr_idx])
        oof_preds[va_idx] = clf.predict_proba(X_tr[va_idx])[:, 1]
        if eval_mask.sum() > 0:
            eval_preds += clf.predict_proba(X_all[eval_mask])[:, 1] / 5.0

    df[out_col] = 0.0
    df.loc[train_mask, out_col] = oof_preds
    if eval_mask.sum() > 0:
        df.loc[eval_mask, out_col] = eval_preds
    return df


def compute_dense_embeddings(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if not HAS_ST:
        print("sentence-transformers not installed, skipping dense embeddings", flush=True)
        return None

    model_name = "BAAI/bge-small-en-v1.5"
    print(f"Encoding dense embeddings with {model_name}...", flush=True)
    try:
        model = SentenceTransformer(model_name)
    except Exception:
        model_name = "all-MiniLM-L6-v2"
        print(f"Fallback to {model_name}...", flush=True)
        model = SentenceTransformer(model_name)

    unique_persons = df[["person", "short_profile_text", "recent_posts_text"]].drop_duplicates("person")
    prof_embs = model.encode(
        unique_persons["short_profile_text"].fillna("").tolist(),
        batch_size=128,
        show_progress_bar=False,
        normalize_embeddings=True
    )
    posts_embs = model.encode(
        unique_persons["recent_posts_text"].fillna("").tolist(),
        batch_size=128,
        show_progress_bar=False,
        normalize_embeddings=True
    )
    person_prof_map = dict(zip(unique_persons["person"], prof_embs))
    person_posts_map = dict(zip(unique_persons["person"], posts_embs))

    unique_msgs = df[["pair", "first_msg_text"]].drop_duplicates("pair")
    msg_embs = model.encode(
        unique_msgs["first_msg_text"].fillna("").str.slice(0, 1000).tolist(),
        batch_size=128,
        show_progress_bar=False,
        normalize_embeddings=True
    )
    msg_emb_map = dict(zip(unique_msgs["pair"], msg_embs))

    p_prof_mat = np.vstack([person_prof_map[p] for p in df["person"]])
    p_posts_mat = np.vstack([person_posts_map[p] for p in df["person"]])
    m_mat = np.vstack([msg_emb_map[p] for p in df["pair"]])
    return p_prof_mat, p_posts_mat, m_mat


def attach_dense_features(
    df: pd.DataFrame,
    emb_triplet: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    train_splits: list[str]
) -> pd.DataFrame:
    if emb_triplet is None:
        return df

    p_prof_mat, p_posts_mat, m_mat = emb_triplet
    df["dense_prof_msg_sim"] = np.sum(p_prof_mat * m_mat, axis=1)
    df["dense_posts_msg_sim"] = np.sum(p_posts_mat * m_mat, axis=1)

    train_mask = df["split"].isin(train_splits).values
    eval_mask = ~train_mask
    X_dense = np.hstack([p_prof_mat, p_posts_mat, m_mat])

    X_tr = X_dense[train_mask]
    y_tr = df.loc[train_mask, "label"].values
    groups_tr = df.loc[train_mask, "person"].values

    oof_preds = np.zeros(train_mask.sum(), dtype=float)
    eval_preds = np.zeros(eval_mask.sum(), dtype=float)

    gkf = GroupKFold(n_splits=5)
    for tr_idx, va_idx in gkf.split(X_tr, y_tr, groups=groups_tr):
        clf = LogisticRegression(C=0.15, max_iter=500, random_state=42)
        clf.fit(X_tr[tr_idx], y_tr[tr_idx])
        oof_preds[va_idx] = clf.predict_proba(X_tr[va_idx])[:, 1]
        if eval_mask.sum() > 0:
            eval_preds += clf.predict_proba(X_dense[eval_mask])[:, 1] / 5.0

    df["oof_dense_score"] = 0.0
    df.loc[train_mask, "oof_dense_score"] = oof_preds
    if eval_mask.sum() > 0:
        df.loc[eval_mask, "oof_dense_score"] = eval_preds

    return df


def run_pipeline(
    base_table: pd.DataFrame,
    emb_triplet: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    train_splits: list[str],
    out_path: Path
) -> None:
    df = base_table.copy()
    df = add_oof_text_predictions(df, "full_person_text", "oof_person_text_score", train_splits, c_val=0.15)
    df = add_oof_text_predictions(df, "all_msg_text", "oof_msg_text_score", train_splits, c_val=0.15)
    df = attach_dense_features(df, emb_triplet, train_splits)

    rank_cols = [
        "oof_person_text_score", "person_msg_sim", "msg_tmpl_diff",
        "first_msg_len", "max_reactions", "custom_words_ratio", "custom_prof_overlap_cnt"
    ]
    if "dense_prof_msg_sim" in df.columns:
        rank_cols.extend(["dense_prof_msg_sim", "dense_posts_msg_sim", "oof_dense_score"])

    for col in rank_cols:
        if col in df.columns:
            df[f"{col}_camp_rank"] = df.groupby("campaign")[col].rank(pct=True)

    follower_cols = [c for c in df.columns if "follower" in c.lower() and not c.endswith("_camp_rank")]
    for col in follower_cols[:2]:
        df[f"{col}_camp_rank"] = df.groupby("campaign")[col].rank(pct=True)

    drop_cols = {
        "pair", "person", "campaign", "split", "label",
        "author_text", "short_profile_text", "posts_text", "recent_posts_text",
        "first_msg_text", "all_msg_text", "camp_template_text",
        "camp_first_template", "full_person_text"
    }
    feature_cols = [c for c in df.columns if c not in drop_cols]

    train = df[df["split"].isin(train_splits)].reset_index(drop=True)
    scored = df[df["split"].isin(["val", "test"])].copy().reset_index(drop=True)

    hgb_preds = np.zeros(len(scored), dtype=float)
    lgb_preds = np.zeros(len(scored), dtype=float)

    gkf = GroupKFold(n_splits=5)
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train, train["label"], groups=train["person"])):
        X_tr, y_tr = train.iloc[tr_idx][feature_cols], train.iloc[tr_idx]["label"]

        hgb = HistGradientBoostingClassifier(
            max_iter=350,
            learning_rate=0.025,
            max_leaf_nodes=15,
            min_samples_leaf=50,
            l2_regularization=5.0,
            random_state=42 + fold
        )
        hgb.fit(X_tr, y_tr)
        hgb_preds += hgb.predict_proba(scored[feature_cols])[:, 1] / 5.0

        gbm = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.025,
            num_leaves=15,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1
        )
        gbm.fit(X_tr, y_tr)
        lgb_preds += gbm.predict_proba(scored[feature_cols])[:, 1] / 5.0

    scored["hgb_rank"] = pd.Series(hgb_preds).groupby(scored["campaign"]).rank(pct=True)
    scored["lgb_rank"] = pd.Series(lgb_preds).groupby(scored["campaign"]).rank(pct=True)
    scored["score"] = 0.55 * scored["hgb_rank"] + 0.45 * scored["lgb_rank"]

    label_tag = "+".join(train_splits)
    print(f"=== Trained on [{label_tag}] ({len(feature_cols)} features) ===", flush=True)
    for part in ("val", "test"):
        s = scored[scored["split"] == part]
        auc, lo, hi, n = within_campaign_auc_ci(s["label"], s["score"], s["campaign"])
        print(f"{part:5} AUC inside a campaign {auc:.4f} [{lo:.4f}, {hi:.4f}]   "
              f"{len(s):,} pairs, {int(s['label'].sum())} replies, {n} campaigns count")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored[["pair", "score"]].to_csv(out_path, index=False)
    print(f"written {out_path.relative_to(Path(__file__).resolve().parent)}")


def main() -> None:
    t0 = time.time()
    data_path = Path(DATA_DIR)
    print("1/4 Loading data and building base features...", flush=True)
    table = build(data_path)
    persons = table["person"].unique().tolist()

    authors_df = load_authors_text(data_path, persons)
    posts_df = load_posts_text(data_path, persons)
    seq_df, camp_templates, camp_first_templates = load_seq_and_camp_features(data_path)

    df = table.merge(authors_df, on="person", how="left")
    df = df.merge(posts_df, on="person", how="left")
    df = df.merge(seq_df, on="pair", how="left")

    df["camp_template_text"] = df["campaign"].map(camp_templates).fillna("")
    df["camp_first_template"] = df["campaign"].map(camp_first_templates).fillna("")
    df["full_person_text"] = (df["author_text"].fillna("") + " " + df["posts_text"].fillna("")).str.strip()

    print(f"2/4 Computing personalization diff, cross-campaign & TF-IDF features ({time.time() - t0:.1f}s)...", flush=True)
    df = add_personalization_diff_features(df)
    df = add_cross_campaign_person_features(df)

    sim_vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    sim_vec.fit(pd.concat([df["full_person_text"], df["all_msg_text"].fillna("")]))
    m_person = sim_vec.transform(df["full_person_text"])
    m_msg = sim_vec.transform(df["all_msg_text"].fillna(""))
    m_tmpl = sim_vec.transform(df["camp_template_text"])

    df["person_msg_sim"] = 1.0 - paired_cosine_distances(m_person, m_msg)
    df["msg_tmpl_diff"] = paired_cosine_distances(m_msg, m_tmpl)

    print(f"3/4 Computing dense embeddings ({time.time() - t0:.1f}s)...", flush=True)
    emb_triplet = compute_dense_embeddings(df)

    print(f"4/4 Running training pipelines ({time.time() - t0:.1f}s)...", flush=True)
    run_pipeline(df, emb_triplet, ["train"], OUT_VAL)
    run_pipeline(df, emb_triplet, ["train", "val"], OUT_FULL)


if __name__ == "__main__":
    main()
