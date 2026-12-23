"""Modular v3 feature engineering for Kairos Outreach.

Builds clearly prefixed feature groups cached in MyDrive/lab2_work/v3/features_v3.parquet:
  - rel2_*    : expanded within-campaign relative features (contact freq, activity, reactions, profile, lead)
  - graph_*   : unlabeled person-campaign bipartite graph numeric context (no person ID, no labels)
  - prof2_*   : structured profile & pre-contact post history numeric features (zero text, no Lab 1)
  - inter_*   : channel and profile-presence interactions + within-(campaign, channel/profile) ranks
  - campctx_* : unlabeled campaign-level context summaries (ablated separately)
  - pers_*    : template-stripped personalized message fragment features + local TF-IDF cosine + rel E5 cosine

Release texts stay strictly in memory on the Colab VM; zero release text is printed or saved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kairos_outreach.data import load_campaigns, load_pairs, load_posts

TAG_RE = re.compile(r"⟨[A-Z0-9_]+⟩")
VAR_RE = re.compile(r"\{\{[^}]+\}\}|\{[a-zA-Z0-9_]+\}")
WORD_RE = re.compile(r"[a-zA-Z0-9_]{2,}", re.UNICODE)


def _add_rel(df: pd.DataFrame, out: dict[str, np.ndarray], campaign: pd.Series,
             cols: list[str], prefix: str, pct: bool = True, z: bool = True,
             diff_mean: bool = False) -> None:
    for col in cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
        grp = s.groupby(campaign)
        if pct:
            out[f"{prefix}pct_{col}"] = grp.rank(pct=True).to_numpy(dtype=np.float32)
        if z:
            mean = grp.transform("mean")
            std = grp.transform("std").replace(0, np.nan)
            out[f"{prefix}z_{col}"] = ((s - mean) / std).to_numpy(dtype=np.float32)
        if diff_mean:
            mean = grp.transform("mean")
            out[f"{prefix}diff_{col}"] = (s - mean).to_numpy(dtype=np.float32)


def build_rel2(pairs: pd.DataFrame, base_feat: pd.DataFrame) -> pd.DataFrame:
    """Hypothesis 1a: expanded within-campaign relative features."""
    df = base_feat.copy()
    df["lead_campaigns_per_person_log"] = np.log1p(
        pd.to_numeric(df["lead_campaigns_per_person"], errors="coerce")
    )
    camp = pairs["campaign"]
    out: dict[str, np.ndarray] = {}

    cont_cols = [
        "lead_campaigns_per_person",
        "lead_campaigns_per_person_log",
        "activity_own_share",
        "activity_latest_post_epoch_days",
        "activity_posts_last_30d_of_feed",
        "activity_posts_last_90d_of_feed",
        "activity_posts_last_365d_of_feed",
        "base_reactions_log_max",
        "base_comments_mean",
        "base_reposts_mean",
        "base_posts_per_30_days",
        "base_n_posts_with_reposts",
        "base_text_len_mean",
        "base_n_skills",
        "base_n_positions",
        "base_n_schools",
        "base_n_languages",
        "lead_industry_frequency",
        "lead_country_frequency",
        "base_first_step",
    ]
    _add_rel(df, out, camp, cont_cols, prefix="rel2_", pct=True, z=True)

    bin_cols = [
        "base_has_profile",
        "base_has_title",
        "base_premium",
        "base_title_senior",
        "base_title_manager",
        "base_email_corporate",
        "base_email_free",
        "base_email_none",
        "base_first_email",
        "base_first_linkedin_invite",
        "base_first_linkedin_message",
    ]
    _add_rel(df, out, camp, bin_cols, prefix="rel2_", pct=False, z=False, diff_mean=True)
    return pd.DataFrame(out, index=pairs.index, dtype=np.float32)


def build_graph(pairs: pd.DataFrame, base_feat: pd.DataFrame) -> pd.DataFrame:
    """Hypothesis 1b: unlabeled person-campaign bipartite graph numeric context.

    Uses ONLY unlabeled release structure (pairs.csv + has_profile). No labels, no person ID.
    """
    p = pairs.copy()
    p["has_profile"] = base_feat["base_has_profile"].to_numpy()
    p["first_step_num"] = pd.to_numeric(p["first_step"], errors="coerce").fillna(0.0)
    p["ind_norm"] = p["lead_industry"].str.strip().str.lower()
    p["ctry_norm"] = p["lead_country"].str.strip().str.lower()
    p["title_norm"] = p["lead_title"].str.strip().str.lower()
    p["senior_key"] = (
        base_feat["base_title_senior"].fillna(0).astype(int).astype(str)
        + "_"
        + base_feat["base_title_manager"].fillna(0).astype(int).astype(str)
    )
    p["ch_prof_key"] = p["first_channel"].astype(str) + "_" + p["has_profile"].fillna(0).astype(int).astype(str)

    # Person-campaign bipartite incidence matrix A (n_people x n_campaigns)
    person_codes, person_uniques = pd.factorize(p["person"], sort=True)
    camp_codes, camp_uniques = pd.factorize(p["campaign"], sort=True)
    n_people = len(person_uniques)
    n_camps = len(camp_uniques)

    A = sparse.csr_matrix(
        (np.ones(len(p), dtype=np.float32), (person_codes, camp_codes)),
        shape=(n_people, n_camps),
    )
    A.sum_duplicates()
    A.data[:] = 1.0

    # Campaign sizes & campaign-campaign overlap matrix M = A^T A (85 x 85)
    camp_sizes = np.asarray(A.sum(axis=0)).ravel().astype(np.float64)
    person_deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float64)
    M = (A.T @ A).toarray().astype(np.float64)
    np.fill_diagonal(M, 0.0)

    # W_cond[c, c'] = |c ∩ c'| / |c|  (how much of campaign c overlaps with c')
    W_cond = M / np.maximum(camp_sizes[:, None], 1.0)
    # Jaccard[c, c'] = |c ∩ c'| / |c ∪ c'|
    union_mat = camp_sizes[:, None] + camp_sizes[None, :] - M
    W_jacc = M / np.maximum(union_mat, 1.0)
    np.fill_diagonal(W_jacc, 0.0)

    # Average person degree inside each campaign
    camp_mean_deg = np.asarray((A.T @ person_deg)).ravel() / np.maximum(camp_sizes, 1.0)
    camp_log_size = np.log1p(camp_sizes)

    # Precompute per-pair bipartite neighborhood features
    # For pair (u, c), sum over c' in C(u) \ {c} = (A @ W_cond.T)[u, c] since diag(W_cond) == 0!
    co_sum_mat = A @ W_cond.T  # shape (n_people, n_camps)
    co_jacc_sum_mat = A @ W_jacc.T

    co_overlap_sum = np.asarray(co_sum_mat[person_codes, camp_codes]).ravel()
    co_jacc_sum = np.asarray(co_jacc_sum_mat[person_codes, camp_codes]).ravel()
    other_deg = np.maximum(person_deg[person_codes] - 1.0, 0.0)
    co_overlap_mean = np.where(other_deg > 0, co_overlap_sum / np.maximum(other_deg, 1.0), 0.0)
    co_jacc_mean = np.where(other_deg > 0, co_jacc_sum / np.maximum(other_deg, 1.0), 0.0)

    # Max overlap / max Jaccard with any other campaign of person u
    person_camps: list[np.ndarray] = [A.indices[A.indptr[u]:A.indptr[u + 1]] for u in range(n_people)]
    co_overlap_max = np.zeros(len(p), dtype=np.float32)
    co_jacc_max = np.zeros(len(p), dtype=np.float32)
    other_camp_size_mean = np.full(len(p), np.nan, dtype=np.float32)
    other_camp_deg_mean = np.full(len(p), np.nan, dtype=np.float32)
    person_all_camp_size_mean = np.zeros(len(p), dtype=np.float32)

    for idx in range(len(p)):
        u = person_codes[idx]
        c = camp_codes[idx]
        cs = person_camps[u]
        person_all_camp_size_mean[idx] = float(camp_log_size[cs].mean())
        if len(cs) > 1:
            others = cs[cs != c]
            co_overlap_max[idx] = float(W_cond[c, others].max())
            co_jacc_max[idx] = float(W_jacc[c, others].max())
            other_camp_size_mean[idx] = float(camp_log_size[others].mean())
            other_camp_deg_mean[idx] = float(camp_mean_deg[others].mean())

    out: dict[str, np.ndarray] = {}
    out["graph_person_log_campaigns"] = np.log1p(person_deg[person_codes]).astype(np.float32)
    out["graph_person_is_single_camp"] = (person_deg[person_codes] == 1).astype(np.float32)
    out["graph_co_overlap_sum"] = co_overlap_sum.astype(np.float32)
    out["graph_co_overlap_mean"] = co_overlap_mean.astype(np.float32)
    out["graph_co_overlap_max"] = co_overlap_max
    out["graph_co_jaccard_mean"] = co_jacc_mean.astype(np.float32)
    out["graph_co_jaccard_max"] = co_jacc_max
    out["graph_co_other_camp_size_mean"] = other_camp_size_mean
    out["graph_co_camp_size_diff"] = (camp_log_size[camp_codes] - person_all_camp_size_mean).astype(np.float32)
    out["graph_co_other_camp_deg_mean"] = other_camp_deg_mean

    # Person-level multi-campaign channel/metadata consistency
    pgrp = p.groupby("person")
    out["graph_person_n_channels"] = pgrp["first_channel"].transform("nunique").to_numpy(dtype=np.float32)
    out["graph_person_email_share"] = p["first_channel"].eq("email").groupby(p["person"]).transform("mean").to_numpy(dtype=np.float32)
    out["graph_person_li_invite_share"] = p["first_channel"].eq("linkedin_invite").groupby(p["person"]).transform("mean").to_numpy(dtype=np.float32)
    out["graph_person_li_msg_share"] = p["first_channel"].eq("linkedin_message").groupby(p["person"]).transform("mean").to_numpy(dtype=np.float32)
    # Share of this person's campaigns that use the same channel as THIS pair
    ch_match = p.groupby(["person", "first_channel"])["campaign"].transform("size") / pgrp["campaign"].transform("size")
    out["graph_person_same_ch_share"] = ch_match.to_numpy(dtype=np.float32)
    p_step_mean = pgrp["first_step_num"].transform("mean")
    out["graph_person_first_step_mean"] = p_step_mean.to_numpy(dtype=np.float32)
    out["graph_person_first_step_diff"] = (p["first_step_num"] - p_step_mean).to_numpy(dtype=np.float32)
    out["graph_person_n_titles"] = pgrp["title_norm"].transform("nunique").to_numpy(dtype=np.float32)
    out["graph_person_n_industries"] = pgrp["ind_norm"].transform("nunique").to_numpy(dtype=np.float32)
    out["graph_person_n_emails"] = pgrp["lead_email"].transform("nunique").to_numpy(dtype=np.float32)

    # Within-campaign segment/channel typicality (share of campaign c with same attribute)
    c_size = p.groupby("campaign")["pair"].transform("size").astype(np.float64)
    for name, col in [
        ("channel", "first_channel"),
        ("email", "lead_email"),
        ("industry", "ind_norm"),
        ("country", "ctry_norm"),
        ("seniority", "senior_key"),
        ("ch_prof", "ch_prof_key"),
        ("first_step", "first_step_num"),
    ]:
        cnt = p.groupby(["campaign", col])["pair"].transform("size").astype(np.float64)
        out[f"graph_camp_{name}_share"] = (cnt / c_size).to_numpy(dtype=np.float32)

    # Campaign-relative versions of core graph features
    gdf = pd.DataFrame(out, index=pairs.index)
    rel_cols = [
        "graph_co_overlap_sum",
        "graph_co_overlap_mean",
        "graph_co_overlap_max",
        "graph_co_jaccard_mean",
        "graph_co_other_camp_size_mean",
        "graph_co_other_camp_deg_mean",
        "graph_person_email_share",
        "graph_person_li_msg_share",
        "graph_person_n_channels",
        "graph_camp_industry_share",
        "graph_camp_country_share",
    ]
    _add_rel(gdf, out, pairs["campaign"], rel_cols, prefix="graph_rel_", pct=True, z=True)
    return pd.DataFrame(out, index=pairs.index, dtype=np.float32)


def _parse_year(d) -> float:
    if isinstance(d, dict):
        y = d.get("year")
        if isinstance(y, (int, float)) and 1960 <= y <= 2030:
            m = d.get("month")
            m_val = float(m) if isinstance(m, (int, float)) and 1 <= m <= 12 else 6.0
            return float(y) + (m_val - 1.0) / 12.0
    return np.nan


def _parse_staff_range(val) -> tuple[float, float]:
    if isinstance(val, dict):
        lo = val.get("start")
        hi = val.get("end")
        lo_f = float(lo) if isinstance(lo, (int, float)) and lo >= 0 else np.nan
        hi_f = float(hi) if isinstance(hi, (int, float)) and hi >= 0 else np.nan
        if np.isfinite(lo_f) and not np.isfinite(hi_f):
            hi_f = lo_f * 2.0
        return lo_f, hi_f
    if isinstance(val, str) and val.strip():
        nums = [float(x) for x in re.findall(r"\d+", val.replace(",", ""))]
        if len(nums) >= 2:
            return nums[0], nums[1]
        if len(nums) == 1:
            return nums[0], nums[0] * 2.0
    return np.nan, np.nan


def build_prof2(data: Path, pairs: pd.DataFrame) -> pd.DataFrame:
    """Structured profile & pre-contact post history numeric features (zero text stored)."""
    unique_people = sorted(pairs["person"].unique())
    prof_rows: dict[str, dict] = {}
    author_dir = data / "authors"
    for person in unique_people:
        fp = author_dir / f"{person}.json"
        if not fp.exists():
            continue
        p = json.loads(fp.read_text(encoding="utf-8"))
        positions = p.get("fullPositions") or p.get("position") or []
        if not isinstance(positions, list):
            positions = []

        # Crawl year anchor (for tenure calculation)
        crawl_str = str(p.get("crawledAt") or "")
        m_yr = re.match(r"(\d{4})-(\d{2})", crawl_str)
        ref_year = (int(m_yr.group(1)) + (int(m_yr.group(2)) - 1) / 12.0) if m_yr else 2026.0

        n_current = 0
        start_years = []
        current_starts = []
        desc_lens = []
        staff_lo, staff_hi = np.nan, np.nan
        cur_titles = []
        cur_industries = []

        for idx_pos, pos in enumerate(positions):
            if not isinstance(pos, dict):
                continue
            sy = _parse_year(pos.get("start"))
            ey = _parse_year(pos.get("end"))
            if np.isfinite(sy):
                start_years.append(sy)
            is_cur = not np.isfinite(ey)
            if is_cur:
                n_current += 1
                if np.isfinite(sy):
                    current_starts.append(sy)
            desc = pos.get("description")
            desc_lens.append(len(desc) if isinstance(desc, str) else 0)
            if idx_pos == 0 or (is_cur and not np.isfinite(staff_lo)):
                lo, hi = _parse_staff_range(pos.get("companyStaffCountRange"))
                if np.isfinite(lo):
                    staff_lo, staff_hi = lo, hi
            if idx_pos < 2 or is_cur:
                if isinstance(pos.get("title"), str):
                    cur_titles.append(pos["title"])
                if isinstance(pos.get("companyIndustry"), str):
                    cur_industries.append(pos["companyIndustry"].strip().lower())

        cur_tenure = float(ref_year - min(current_starts)) if current_starts else (
            float(ref_year - max(start_years)) if start_years else np.nan
        )
        if np.isfinite(cur_tenure):
            cur_tenure = float(np.clip(cur_tenure, 0.0, 50.0))
        career_yrs = float(np.clip(ref_year - min(start_years), 0.0, 60.0)) if start_years else np.nan

        proj = p.get("projects")
        if isinstance(proj, dict):
            n_proj = len(proj.get("items") or [])
        elif isinstance(proj, list):
            n_proj = len(proj)
        else:
            n_proj = 0

        loc = p.get("primaryLocale")
        is_en = int(isinstance(loc, dict) and str(loc.get("language") or "").lower() == "en")
        geo = p.get("geo")
        geo_country = ""
        if isinstance(geo, dict):
            geo_country = str(geo.get("country") or geo.get("full") or "").strip().lower()

        foll = p.get("followers")
        foll_log = np.log1p(foll) if isinstance(foll, (int, float)) and foll >= 0 else np.nan

        n_cert = len(p.get("certifications") or [])
        n_vol = len(p.get("volunteering") or [])
        n_hon = len(p.get("honors") or [])
        n_crs = len(p.get("courses") or [])
        n_pub = len(p.get("publications") or [])
        n_sup_loc = len(p.get("supportedLocales") or [])
        completeness = sum(
            1 for flag in [
                bool(p.get("headline")),
                bool(p.get("summary")),
                len(positions) > 0,
                len(p.get("educations") or []) > 0,
                len(p.get("skills") or []) > 0,
                len(p.get("languages") or []) > 0,
                n_cert > 0,
                n_vol > 0,
                n_hon > 0,
            ] if flag
        )
        mid_staff = 0.5 * (staff_lo + staff_hi) if np.isfinite(staff_lo) and np.isfinite(staff_hi) else np.nan

        prof_rows[person] = dict(
            prof2_is_creator=float(bool(p.get("isCreator"))),
            prof2_is_open_to_work=float(bool(p.get("isOpenToWork"))),
            prof2_is_hiring=float(bool(p.get("isHiring"))),
            prof2_is_top_voice=float(bool(p.get("isTopVoice"))),
            prof2_n_certifications=float(n_cert),
            prof2_n_volunteering=float(n_vol),
            prof2_n_honors=float(n_hon),
            prof2_n_courses=float(n_crs),
            prof2_n_publications=float(n_pub),
            prof2_n_projects=float(n_proj),
            prof2_n_supported_locales=float(n_sup_loc),
            prof2_is_en_locale=float(is_en),
            prof2_n_current_roles=float(n_current),
            prof2_current_tenure_yrs=cur_tenure,
            prof2_career_yrs=career_yrs,
            prof2_pos_desc_share=float(np.mean([d > 0 for d in desc_lens])) if desc_lens else np.nan,
            prof2_pos_desc_len_mean=float(np.mean(desc_lens)) if desc_lens else np.nan,
            prof2_company_size_lo_log=float(np.log1p(staff_lo)) if np.isfinite(staff_lo) else np.nan,
            prof2_company_size_mid_log=float(np.log1p(mid_staff)) if np.isfinite(mid_staff) else np.nan,
            prof2_followers_per_pos=float(foll_log - np.log1p(len(positions))) if np.isfinite(foll_log) else np.nan,
            prof2_completeness=float(completeness),
            _geo_country=geo_country,
            _cur_ind_set=set(cur_industries),
            _cur_title_toks=set(WORD_RE.findall(((p.get("headline") or "") + " " + " ".join(cur_titles)).lower())),
        )

    # Pre-contact post history extra numeric features
    post_rows: dict[str, dict] = {}
    post_dir = data / "posts"
    for person in unique_people:
        fp = post_dir / f"{person}.json"
        if not fp.exists():
            continue
        feed = json.loads(fp.read_text(encoding="utf-8")).get("posts") or []
        if not feed:
            post_rows[person] = dict(prof2_has_posts=0.0)
            continue
        ts_list = []
        own_reacts, own_comms, own_reps = [], [], []
        n_reposted, n_mentions, n_comp_mentions, n_with_comm = 0, 0, 0, 0
        own_ts_react = []
        for post in feed:
            ts = post.get("postedDateTimestamp")
            if isinstance(ts, (int, float)) and ts > 0:
                ts_list.append(float(ts))
            a = post.get("author")
            is_own = isinstance(a, dict) and a.get("code") == person
            if post.get("reposted") or not is_own:
                n_reposted += 1
            if post.get("mentions"):
                n_mentions += 1
            if post.get("companyMentions"):
                n_comp_mentions += 1
            if is_own:
                r = float(post.get("totalReactionCount") or 0)
                c = float(post.get("commentsCount") or 0)
                rp = float(post.get("repostsCount") or 0)
                own_reacts.append(r)
                own_comms.append(c)
                own_reps.append(rp)
                if c > 0:
                    n_with_comm += 1
                if isinstance(ts, (int, float)) and ts > 0:
                    own_ts_react.append((float(ts), np.log1p(r)))

        n_all = len(feed)
        ts_sorted = sorted(ts_list)
        span_days = (ts_sorted[-1] - ts_sorted[0]) / 86_400_000.0 if len(ts_sorted) >= 2 else 0.0
        gaps = np.diff(ts_sorted) / 86_400_000.0 if len(ts_sorted) >= 2 else np.array([])
        med_gap = float(np.median(gaps)) if len(gaps) else np.nan

        if own_reacts:
            r_sum = sum(own_reacts)
            c_per_r = sum(own_comms) / max(1.0, r_sum)
            rp_per_r = sum(own_reps) / max(1.0, r_sum)
            r_log = np.log1p(own_reacts)
            r_std = float(np.std(r_log)) if len(r_log) >= 2 else 0.0
            comm_share = n_with_comm / len(own_reacts)
            if len(own_ts_react) >= 6:
                own_ts_react.sort(key=lambda x: x[0], reverse=True)
                rec_ratio = float(np.mean([x[1] for x in own_ts_react[:5]]) - np.mean([x[1] for x in own_ts_react]))
            else:
                rec_ratio = np.nan
        else:
            c_per_r, rp_per_r, r_std, comm_share, rec_ratio = np.nan, np.nan, np.nan, np.nan, np.nan

        post_rows[person] = dict(
            prof2_has_posts=1.0,
            prof2_post_span_days_log=float(np.log1p(max(0.0, span_days))),
            prof2_post_gap_median_log=float(np.log1p(max(0.0, med_gap))) if np.isfinite(med_gap) else np.nan,
            prof2_post_comm_per_react=float(c_per_r) if np.isfinite(c_per_r) else np.nan,
            prof2_post_rep_per_react=float(rp_per_r) if np.isfinite(rp_per_r) else np.nan,
            prof2_post_react_log_std=r_std,
            prof2_post_with_comm_share=float(comm_share) if np.isfinite(comm_share) else np.nan,
            prof2_post_recent5_react_diff=rec_ratio,
            prof2_post_mentions_share=float(n_mentions / n_all),
            prof2_post_comp_mentions_share=float(n_comp_mentions / n_all),
            prof2_post_reposted_share=float(n_reposted / n_all),
        )

    # Assemble pair-level frame + pair-vs-profile match indicators
    num_prof_cols = [k for k in next(iter(prof_rows.values())).keys() if not k.startswith("_")]
    prof_df = pd.DataFrame.from_dict(
        {person: {k: v[k] for k in num_prof_cols} for person, v in prof_rows.items()},
        orient="index",
    )
    post_df = pd.DataFrame.from_dict(post_rows, orient="index")

    out_df = pairs[["person"]].join(prof_df, on="person").join(post_df, on="person").drop(columns="person")

    # Pair-specific profile match features (numeric only)
    geo_match = np.full(len(pairs), np.nan, dtype=np.float32)
    ind_match = np.full(len(pairs), np.nan, dtype=np.float32)
    title_ov = np.full(len(pairs), np.nan, dtype=np.float32)
    for i, row in enumerate(pairs.itertuples(index=False)):
        pr = prof_rows.get(row.person)
        if pr is None:
            continue
        lc = str(row.lead_country or "").strip().lower()
        if lc and pr["_geo_country"]:
            geo_match[i] = float(lc in pr["_geo_country"] or pr["_geo_country"] in lc)
        li = str(row.lead_industry or "").strip().lower()
        if li and pr["_cur_ind_set"]:
            ind_match[i] = float(any(li in ci or ci in li for ci in pr["_cur_ind_set"]))
        lt = set(WORD_RE.findall(str(row.lead_title or "").lower()))
        if lt and pr["_cur_title_toks"]:
            title_ov[i] = float(len(lt & pr["_cur_title_toks"]) / len(lt))
    out_df["prof2_geo_matches_lead"] = geo_match
    out_df["prof2_ind_matches_lead"] = ind_match
    out_df["prof2_title_overlap_lead"] = title_ov

    # Campaign-relative versions of top prof2 features
    rel_out: dict[str, np.ndarray] = {}
    _add_rel(
        out_df, rel_out, pairs["campaign"],
        [
            "prof2_company_size_mid_log",
            "prof2_current_tenure_yrs",
            "prof2_career_yrs",
            "prof2_n_current_roles",
            "prof2_n_certifications",
            "prof2_completeness",
            "prof2_followers_per_pos",
            "prof2_post_span_days_log",
            "prof2_post_comm_per_react",
            "prof2_post_mentions_share",
            "prof2_title_overlap_lead",
        ],
        prefix="prof2_rel_", pct=True, z=True,
    )
    _add_rel(out_df, rel_out, pairs["campaign"], ["prof2_is_creator", "prof2_has_posts"],
             prefix="prof2_rel_", pct=False, z=False, diff_mean=True)
    for k, v in rel_out.items():
        out_df[k] = v
    return out_df.astype(np.float32)


def build_inter(pairs: pd.DataFrame, combined: pd.DataFrame) -> pd.DataFrame:
    """Hypothesis 1c: regularized channel & profile-presence interactions + nested ranks."""
    out: dict[str, np.ndarray] = {}
    is_email = pairs["first_channel"].eq("email").to_numpy(dtype=np.float32)
    is_li_inv = pairs["first_channel"].eq("linkedin_invite").to_numpy(dtype=np.float32)
    is_li_msg = pairs["first_channel"].eq("linkedin_message").to_numpy(dtype=np.float32)
    has_prof = combined["base_has_profile"].fillna(0).to_numpy(dtype=np.float32)

    # Channel interactions for top within-campaign signals (zero when not in that channel -> NaN kept for missing)
    ch_cols = [
        "rel_z_base_followers_log",
        "rel2_z_base_n_skills",
        "rel_z_base_summary_len",
        "rel2_z_activity_latest_post_epoch_days",
        "rel2_z_activity_own_share",
        "rel_z_base_reactions_log_mean",
        "rel2_z_lead_campaigns_per_person_log",
        "graph_rel_z_graph_co_overlap_sum",
        "rel2_diff_base_has_profile",
        "rel2_diff_base_has_title",
        "rel2_diff_base_email_corporate",
    ]
    for col in ch_cols:
        if col not in combined.columns:
            continue
        v = combined[col].to_numpy(dtype=np.float32)
        out[f"inter_email_x_{col}"] = np.where(is_email > 0.5, v, np.nan).astype(np.float32)
        out[f"inter_li_inv_x_{col}"] = np.where(is_li_inv > 0.5, v, np.nan).astype(np.float32)
        out[f"inter_li_msg_x_{col}"] = np.where(is_li_msg > 0.5, v, np.nan).astype(np.float32)

    # Profile-presence interactions for non-profile features
    prof_cols = [
        "rel2_z_lead_campaigns_per_person_log",
        "graph_rel_z_graph_co_overlap_sum",
        "rel_z_base_title_len",
        "base_has_title",
        "base_email_corporate",
        "graph_camp_industry_share",
        "graph_camp_country_share",
    ]
    for col in prof_cols:
        if col not in combined.columns:
            continue
        v = combined[col].to_numpy(dtype=np.float32)
        out[f"inter_hasprof1_x_{col}"] = np.where(has_prof > 0.5, v, np.nan).astype(np.float32)
        out[f"inter_hasprof0_x_{col}"] = np.where(has_prof < 0.5, v, np.nan).astype(np.float32)

    # Within-(campaign, first_channel) and within-(campaign, has_profile) percentiles
    camp_ch = pairs["campaign"].astype(str) + "|" + pairs["first_channel"].astype(str)
    camp_pr = pairs["campaign"].astype(str) + "|" + pd.Series(has_prof.astype(int), index=pairs.index).astype(str)
    for col in ["base_followers_log", "lead_campaigns_per_person", "base_n_skills", "activity_latest_post_epoch_days"]:
        if col in combined.columns:
            s = combined[col]
            out[f"inter_cch_pct_{col}"] = s.groupby(camp_ch).rank(pct=True).to_numpy(dtype=np.float32)
    for col in ["lead_campaigns_per_person", "base_title_len", "graph_co_overlap_sum"]:
        if col in combined.columns:
            s = combined[col]
            out[f"inter_cpr_pct_{col}"] = s.groupby(camp_pr).rank(pct=True).to_numpy(dtype=np.float32)

    return pd.DataFrame(out, index=pairs.index, dtype=np.float32)


def build_campctx(pairs: pd.DataFrame, base_feat: pd.DataFrame) -> pd.DataFrame:
    """Unlabeled campaign-level context summaries (ablated separately to monitor intercept overfitting)."""
    camp = pairs["campaign"]
    out: dict[str, np.ndarray] = {}
    out["campctx_size_log"] = np.log1p(pairs.groupby("campaign")["pair"].transform("size")).to_numpy(dtype=np.float32)
    out["campctx_profile_rate"] = base_feat["base_has_profile"].groupby(camp).transform("mean").to_numpy(dtype=np.float32)
    out["campctx_email_rate"] = pairs["first_channel"].eq("email").groupby(camp).transform("mean").to_numpy(dtype=np.float32)
    out["campctx_li_msg_rate"] = pairs["first_channel"].eq("linkedin_message").groupby(camp).transform("mean").to_numpy(dtype=np.float32)
    out["campctx_mean_log_cpp"] = np.log1p(base_feat["lead_campaigns_per_person"]).groupby(camp).transform("mean").to_numpy(dtype=np.float32)
    out["campctx_mean_foll_log"] = base_feat["base_followers_log"].groupby(camp).transform("mean").to_numpy(dtype=np.float32)
    out["campctx_n_channels"] = pairs.groupby("campaign")["first_channel"].transform("nunique").to_numpy(dtype=np.float32)
    out["campctx_corp_email_rate"] = base_feat["base_email_corporate"].groupby(camp).transform("mean").to_numpy(dtype=np.float32)
    return pd.DataFrame(out, index=pairs.index, dtype=np.float32)


def build_pers(data: Path, work: Path, pairs: pd.DataFrame) -> pd.DataFrame:
    """Hypothesis 2: template-stripped personalized message fragments + local TF-IDF cosine + rel E5 cosine.

    Texts stay strictly in memory; only numeric scores & missingness masks are returned.
    """
    plans = {}
    for cname, steps in load_campaigns(data).items():
        plans[cname] = {
            (str(s.get("step", i)), str(s.get("channel", "")), str(s.get("branch", ""))): (
                str(s.get("subject_template") or ""),
                str(s.get("body_template") or ""),
            )
            for i, s in enumerate(steps)
        }

    camp_by_pair = pairs.set_index("pair")["campaign"].to_dict()
    pair_resid_text: dict[str, str] = {}
    pair_stats: dict[str, dict] = {}

    with (data / "sequences.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            pair = rec["pair"]
            cname = camp_by_pair[pair]
            pmap = plans[cname]

            jacc_all = []
            resid_toks_all: list[str] = []
            n_tot_toks = 0
            n_empty_tmpl = 0
            n_steps_resid = 0
            quote_cnt = 0
            recip_cnt = 0
            org_cnt = 0

            for i, st in enumerate(rec["steps"]):
                key = (str(st.get("step", i)), str(st.get("channel", "")), str(st.get("branch", "")))
                subj_t, body_t = pmap.get(key, ("", ""))
                tmpl_full = (subj_t + " " + body_t).strip()
                actual_full = ((st.get("subject") or "") + " " + (st.get("text") or "")).strip()

                quote_cnt += actual_full.count("⟨QUOTE⟩")
                recip_cnt += actual_full.count("⟨RECIPIENT⟩")
                org_cnt += actual_full.count("⟨RECIPIENT_ORG⟩")

                a_clean = VAR_RE.sub(" ", TAG_RE.sub(" ", actual_full)).lower()
                a_toks = WORD_RE.findall(a_clean)
                n_tot_toks += len(a_toks)

                if tmpl_full:
                    t_clean = VAR_RE.sub(" ", TAG_RE.sub(" ", tmpl_full)).lower()
                    t_toks = set(WORD_RE.findall(t_clean))
                    a_set = set(a_toks)
                    jacc_all.append(len(t_toks & a_set) / max(1, len(t_toks | a_set)))
                    extra = [tok for tok in a_toks if tok not in t_toks]
                    if extra:
                        resid_toks_all.extend(extra)
                        if len(set(extra)) >= 3:
                            n_steps_resid += 1
                else:
                    n_empty_tmpl += 1
                    if a_toks:
                        resid_toks_all.extend(a_toks)
                        if len(set(a_toks)) >= 3:
                            n_steps_resid += 1

            n_steps = max(1, len(rec["steps"]))
            has_resid = float(len(resid_toks_all) >= 3)
            if has_resid:
                pair_resid_text[pair] = " ".join(resid_toks_all)
            pair_stats[pair] = dict(
                pers_has_residual=has_resid,
                pers_residual_tokens_log=float(np.log1p(len(resid_toks_all))),
                pers_residual_ratio=float(len(resid_toks_all) / max(1, n_tot_toks)),
                pers_template_jaccard_mean=float(np.mean(jacc_all)) if jacc_all else np.nan,
                pers_template_jaccard_first=float(jacc_all[0]) if jacc_all else np.nan,
                pers_n_steps_with_residual=float(n_steps_resid),
                pers_empty_tmpl_share=float(n_empty_tmpl / n_steps),
                pers_quote_count=float(quote_cnt),
                pers_recip_tag_count=float(recip_cnt),
                pers_org_tag_count=float(org_cnt),
            )

    # Local TF-IDF cosine between personalized residual fragment and profile / pre-contact posts
    # Only computed for pairs with non-empty residual text; explicit mask pers_has_residual!
    resid_pairs = sorted(pair_resid_text.keys())
    tfidf_prof_cos: dict[str, float] = {}
    tfidf_post_cos: dict[str, float] = {}

    if resid_pairs:
        pair_to_person = pairs.set_index("pair")["person"].to_dict()
        needed_people = sorted({pair_to_person[pr] for pr in resid_pairs})
        prof_texts: dict[str, str] = {}
        post_texts: dict[str, str] = {}
        for person in needed_people:
            afp = data / "authors" / f"{person}.json"
            if afp.exists():
                pr_obj = json.loads(afp.read_text(encoding="utf-8"))
                parts = [pr_obj.get("headline") or "", pr_obj.get("summary") or ""]
                for pos in pr_obj.get("fullPositions") or pr_obj.get("position") or []:
                    if isinstance(pos, dict):
                        parts.extend([pos.get("title") or "", pos.get("description") or ""])
                txt = " ".join(WORD_RE.findall(" ".join(str(x) for x in parts).lower()))
                if txt:
                    prof_texts[person] = txt
            pfp = data / "posts" / f"{person}.json"
            if pfp.exists():
                feed = json.loads(pfp.read_text(encoding="utf-8")).get("posts") or []
                txt = " ".join(WORD_RE.findall(" ".join(str(p.get("text") or "") for p in feed[:30]).lower()))
                if txt:
                    post_texts[person] = txt

        corpus_docs: list[str] = []
        resid_idx: dict[str, int] = {}
        prof_idx: dict[str, int] = {}
        post_idx: dict[str, int] = {}
        for pr in resid_pairs:
            resid_idx[pr] = len(corpus_docs)
            corpus_docs.append(pair_resid_text[pr])
        for person, txt in prof_texts.items():
            prof_idx[person] = len(corpus_docs)
            corpus_docs.append(txt)
        for person, txt in post_texts.items():
            post_idx[person] = len(corpus_docs)
            corpus_docs.append(txt)

        if len(corpus_docs) >= 2:
            vec = TfidfVectorizer(min_df=2, max_features=30000, sublinear_tf=True)
            mat = vec.fit_transform(corpus_docs)
            for pr in resid_pairs:
                person = pair_to_person[pr]
                ri = resid_idx[pr]
                if person in prof_idx:
                    tfidf_prof_cos[pr] = float(mat[ri].multiply(mat[prof_idx[person]]).sum())
                if person in post_idx:
                    tfidf_post_cos[pr] = float(mat[ri].multiply(mat[post_idx[person]]).sum())

    out_df = pd.DataFrame.from_dict(pair_stats, orient="index").reindex(pairs["pair"]).reset_index(drop=True)
    out_df["pers_tfidf_cos_profile"] = [tfidf_prof_cos.get(pr, np.nan) for pr in pairs["pair"]]
    out_df["pers_tfidf_cos_posts"] = [tfidf_post_cos.get(pr, np.nan) for pr in pairs["pair"]]

    # Campaign-relative E5 cosine similarities from existing cache (zero GPU cost!)
    cos_path = work / "e5" / "cosine.parquet"
    if cos_path.exists():
        cos = pd.read_parquet(cos_path).set_index("pair").reindex(pairs["pair"]).reset_index(drop=True)
        rel_cos: dict[str, np.ndarray] = {}
        _add_rel(cos, rel_cos, pairs["campaign"], list(cos.columns), prefix="pers_e5rel_", pct=True, z=True)
        for k, v in rel_cos.items():
            out_df[k] = v

    # Campaign-relative versions of residual length / jaccard
    rel_p: dict[str, np.ndarray] = {}
    _add_rel(
        out_df, rel_p, pairs["campaign"],
        ["pers_residual_tokens_log", "pers_template_jaccard_mean", "pers_tfidf_cos_profile", "pers_tfidf_cos_posts"],
        prefix="pers_rel_", pct=True, z=True,
    )
    for k, v in rel_p.items():
        out_df[k] = v
    return out_df.astype(np.float32)


def build_all(data: Path, work: Path, force: bool = False) -> Path:
    v3_dir = work / "v3"
    v3_dir.mkdir(parents=True, exist_ok=True)
    out_path = v3_dir / "features_v3.parquet"
    marker_path = v3_dir / "features_v3_meta.json"
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    if not force and out_path.exists() and marker_path.exists():
        meta = json.loads(marker_path.read_text())
        if meta.get("code_hash") == code_hash:
            print(json.dumps({"cached": True, **meta}), flush=True)
            return out_path

    pairs = load_pairs(data).reset_index(drop=True)
    base_feat = pd.read_parquet(work / "features.parquet").set_index("pair").loc[pairs["pair"]].reset_index(drop=True)

    rel2_df = build_rel2(pairs, base_feat)
    graph_df = build_graph(pairs, base_feat)
    prof2_df = build_prof2(data, pairs)
    combined = pd.concat([base_feat, rel2_df, graph_df, prof2_df], axis=1)
    inter_df = build_inter(pairs, combined)
    campctx_df = build_campctx(pairs, base_feat)
    pers_df = build_pers(data, work, pairs)

    full = pd.concat([pairs[["pair"]], rel2_df, graph_df, prof2_df, inter_df, campctx_df, pers_df], axis=1)
    if full.columns.duplicated().any():
        dups = full.columns[full.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate columns generated: {dups}")

    tmp = out_path.with_suffix(".tmp.parquet")
    full.to_parquet(tmp, index=False)
    tmp.replace(out_path)

    groups = {
        "rel2": len(rel2_df.columns),
        "graph": len(graph_df.columns),
        "prof2": len(prof2_df.columns),
        "inter": len(inter_df.columns),
        "campctx": len(campctx_df.columns),
        "pers": len(pers_df.columns),
    }
    meta = dict(
        code_hash=code_hash,
        rows=int(len(full)),
        total_new_features=int(full.shape[1] - 1),
        groups=groups,
        pers_nonnull={
            c: int(pers_df[c].notna().sum())
            for c in ["pers_has_residual", "pers_template_jaccard_mean", "pers_tfidf_cos_profile", "pers_tfidf_cos_posts"]
            if c in pers_df.columns
        },
    )
    marker_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"cached": False, **meta}, indent=2), flush=True)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    build_all(args.data, args.work, force=args.force)
