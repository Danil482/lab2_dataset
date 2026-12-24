from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import StandardScaler

from kairos_outreach.data import load_pairs, load_profile
from kairos_outreach.features import build

KEYS = ["pair", "person", "campaign", "split", "label"]
TAGS = re.compile(r"⟨[^⟩]*⟩|<[^>]*>|\b(?:AUTHOR|PERSON|ORG|COMPANY|PAIR|CAMPAIGN|USER|POST)_\d+\b"
                  r"|https?://\S+|\S+@\S+\.\S+", re.IGNORECASE)


def clean(value):
    return " ".join(TAGS.sub(" ", str(value or "")).lower().split())


def validate(pairs):
    if not pairs["pair"].is_unique or pairs.duplicated(["person", "campaign"]).any():
        raise ValueError("Duplicate pair or person/campaign key")
    if set(pairs["split"]) != {"train", "val", "test"}:
        raise ValueError("Use the official train/val/test partitions")
    if pairs.groupby("person")["split"].nunique().max() != 1:
        raise ValueError("A person is present in multiple splits")
    if not pairs["label"].isin([0, 1]).all():
        raise ValueError("Invalid label")


def split_summary(pairs):
    g = pairs.groupby(["split", "campaign"]).label.agg(["sum", "size"])
    mass = g["sum"] * (g["size"] - g["sum"])
    out = pairs.groupby("split").agg(people=("person", "nunique"), pairs=("pair", "size"),
                                     replies=("label", "sum"))
    out["reply_pct"] = 100 * out.replies / out.pairs
    out["eligible_campaigns"] = (mass > 0).groupby(level=0).sum()
    out["comparisons"] = mass.groupby(level=0).sum()
    return out.loc[["train", "val", "test"]]


def author_info(root, person):
    p = load_profile(person, root)
    feed = json.loads((root / "posts" / f"{person}.json").read_text(encoding="utf-8"))
    own = [q for q in feed["posts"] if isinstance(q.get("author"), dict)
           and q["author"].get("code") == person]
    own.sort(key=lambda q: float(q.get("postedDateTimestamp") or 0), reverse=True)
    words = [str(q.get("text") or "") for q in own]
    recent = clean(" ".join(t[:1100] for t in words[:10]))
    skills = [s.get("name") if isinstance(s, dict) else s
              for s in (p.get("skills") or [])[:25]]
    headline = clean(p.get("headline"))
    about = clean(" ".join(str(v) for v in [headline, p.get("summary"), *skills]
                           if isinstance(v, str)))[:5000]
    info = {"profile": about, "posts": recent, "headline": headline,
            "own_count": len(own), "feed_count": len(feed["posts"]),
            "headline_sections": headline.count("|") + headline.count("•"),
            "summary_words": len(clean(p.get("summary")).split()),
            "has_own_text": int(bool(recent))}
    positions = p.get("position") or []
    main = positions[0] if positions and isinstance(positions[0], dict) else {}
    staff = re.search(r"\d+", str(main.get("companyStaffCountRange") or "").replace(",", ""))
    info.update({
        "creator": int(bool(p.get("isCreator"))),
        "locale_en": int((p.get("primaryLocale") or {}).get("language") == "en"),
        "n_locales": len(p.get("supportedLocales") or []),
        "n_certificates": len(p.get("certifications") or []),
        "has_volunteering": int(bool(p.get("volunteering"))),
        "n_honors": len(p.get("honors") or []),
        "has_publications": int(bool(p.get("publications"))),
        "active_jobs": len(positions),
        "company_min_size_log": np.log1p(float(staff.group())) if staff else np.nan,
        "work_text": clean(main.get("title")) + " " + clean(main.get("companyIndustry")),
    })
    if own:
        reactions = np.array([q.get("totalReactionCount") or 0 for q in own], float)
        comments = np.array([q.get("commentsCount") or 0 for q in own], float)
        followers = max(0, float(p.get("followers") or 0))
        info.update({
            "original_share": len(own) / len(feed["posts"]),
            "reactions_median_log": np.log1p(np.median(reactions)),
            "reply_activity": np.mean(comments > 0),
            "responses_per_reaction": np.log1p(comments.sum()) - np.log1p(reactions.sum()),
            "audience_engagement": np.log1p(reactions.mean()) - np.log1p(followers),
            "question_share": np.mean(["?" in t for t in words]),
            "tag_share": np.mean(["#" in t for t in words]),
            "post_words_median": np.median([len(t.split()) for t in words]),
            "empty_text_share": np.mean([not t.strip() for t in words]),
        })
    return info


def planned_messages(root, keys):
    records = []
    first_step = dict(zip(keys.pair, keys.first_step.astype(str)))
    with (root / "sequences.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            steps = row["steps"]
            pair = row["pair"]
            def content(step):
                return (step.get("subject") or "") + " " + (step.get("text") or "")
            first = next((s for s in steps if str(s.get("step")) == first_step[pair]),
                         steps[0] if steps else {})
            raw = " ".join(content(step) for step in steps)
            text = clean(raw)
            records.append({
                "pair": pair, "message": text[:12000], "opening": clean(content(first))[:3500],
                "msg_words": len(text.split()), "msg_questions": raw.count("?"),
                "msg_quotes": raw.count("⟨QUOTE⟩"), "msg_recipient": raw.count("⟨RECIPIENT⟩"),
                "msg_organisation": raw.count("⟨RECIPIENT_ORG⟩"),
                "first_words": len(clean(content(first)).split()),
                "msg_unique_share": len(set(text.split())) / max(1, len(text.split())),
            })
    frame = pd.DataFrame.from_records(records).set_index("pair")
    if not frame.index.is_unique or set(frame.index) != set(keys.pair):
        raise ValueError("Missing or unexpected planned sequences")
    return frame.loc[keys.pair].reset_index(drop=True)



@dataclass
class Source:
    keys: pd.DataFrame
    base: pd.DataFrame
    style: pd.DataFrame
    people: pd.DataFrame
    documents: pd.Series
    queries: pd.Series
    coverage: pd.DataFrame


def read_source(root):
    root = Path(root)
    pairs = load_pairs(root)
    validate(pairs)
    baseline = build(root)
    if not baseline.pair.equals(pairs.pair):
        raise ValueError("Pair order changed")
    base = baseline.drop(columns=KEYS).copy()
    keys = pairs[KEYS].copy()
    keys.loc[keys.split == "test", "label"] = np.nan
    ids = pairs.loc[base.has_profile.eq(1), "person"].unique()
    cache = {p: author_info(root, p) for p in ids}
    prof = pd.DataFrame.from_dict(cache, orient="index").reindex(keys.person).reset_index(drop=True)
    plans = planned_messages(root, pairs)
    lead = (pairs.lead_title + " " + pairs.lead_industry + " " + pairs.lead_country).map(clean)
    docs = (lead + " " + prof.work_text.fillna("") + " " + prof.profile.fillna("") +
            " " + prof.posts.fillna("")).str.strip()
    more = ["creator", "locale_en", "n_locales", "n_certificates", "has_volunteering",
            "n_honors", "has_publications", "active_jobs", "company_min_size_log"]
    style = pd.concat([base, prof.drop(columns=["work_text", "profile", "posts", "headline"] + more),
                       plans.drop(columns=["message", "opening"])], axis=1).astype(float)
    people = pd.concat([style, prof[more]], axis=1).astype(float)
    availability = pd.DataFrame({"profile_pct": base.has_profile, "text_pct": prof.profile.fillna("").ne(""),
                                 "post_pct": prof.posts.fillna("").ne(""), "message_pct": plans.message.ne("")})
    coverage = availability.groupby(keys.split).mean().mul(100).loc[["train", "val", "test"]]
    return Source(keys, base, style, people, docs, plans.message, coverage)



def row_sum(a):
    return np.asarray(a.sum(axis=1)).ravel()


def retrieval_features(D, Q, reference, graph_queries, k1=1.2, b=.75):
    def binary(x):
        y = x.copy()
        y.data.fill(1)
        return y

    n = reference.shape[0]
    df = np.asarray(reference.getnnz(axis=0)).ravel()
    idf = np.log1p((n - df + .5) / (df + .5))
    length = row_sum(D)
    average = max(float(row_sum(reference).mean()), 1e-8)
    norm = k1 * (1 - b + b * length / average)
    db, qb = binary(D), binary(Q)
    matched = D.multiply(qb).tocoo()
    score = idf[matched.col] * (k1 + 1) * matched.data / (matched.data + norm[matched.row])
    bm25 = np.bincount(matched.row, weights=score, minlength=D.shape[0])
    union = db.getnnz(axis=1) + qb.getnnz(axis=1)
    common = np.bincount(matched.row, minlength=D.shape[0]).astype(float)
    degree = df + np.asarray(graph_queries.getnnz(axis=0)).ravel()
    weights = np.zeros_like(degree, dtype=float)
    ok = degree > 1
    weights[ok] = 1 / np.log(degree[ok])
    aa = np.bincount(matched.row, weights=weights[matched.col], minlength=D.shape[0])
    result = pd.DataFrame(dict(bm25=bm25, shared=common,
                               jaccard=common / np.maximum(1, union-common), adamic_adar=aa))
    missing = (length == 0) | (qb.getnnz(axis=1) == 0)
    result.loc[missing, :] = np.nan
    return result


@dataclass
class TextView:
    tokens: sparse.csr_matrix
    links: pd.DataFrame
    terms: int


def text_view(data, train):
    di, docs = pd.factorize(data.documents, sort=False)
    qi, queries = pd.factorize(data.queries, sort=False)
    doc_idx = np.unique(di[train])
    query_idx = np.unique(qi[train])
    doc_idx = doc_idx[docs[doc_idx] != ""]
    query_idx = query_idx[queries[query_idx] != ""]
    vectorizer = CountVectorizer(stop_words="english", min_df=2, max_features=24000,
                                 token_pattern=r"(?u)\b[^\W\d_]{2,}\b", dtype=np.float32)
    vectorizer.fit(docs[doc_idx])
    D = sparse.csr_matrix(vectorizer.transform(docs))
    Q = sparse.csr_matrix(vectorizer.transform(queries))
    ref = D[doc_idx]
    tfidf = TfidfTransformer(sublinear_tf=True, norm="l2").fit(ref)
    tokens = sparse.csr_matrix(tfidf.transform(D))[di]
    links = retrieval_features(D[di], Q[qi], ref, Q[query_idx])
    return TextView(tokens, links, D.shape[1])


COMPACT = ["followers_log", "first_email", "first_linkedin_invite", "first_linkedin_message",
           "first_step", "has_title", "title_len", "title_senior", "title_manager", "email_free",
           "email_none", "has_profile", "premium", "creator", "locale_en", "n_languages",
           "n_positions", "n_skills", "headline_len", "summary_len", "company_min_size_log",
           "has_own_text", "feed_count", "own_count", "posts_per_30_days", "reactions_log_mean",
           "msg_words", "first_words", "msg_questions", "msg_quotes", "msg_organisation"]


def scaled_numeric(people, train):
    mat = people[COMPACT].copy()
    logged = ["first_step", "title_len", "headline_len", "summary_len", "own_count", "feed_count",
              "posts_per_30_days", "msg_words", "first_words", "n_positions", "n_skills"]
    mat[logged] = np.log1p(mat[logged])
    mat = mat.fillna(mat.iloc[train].median()).fillna(0)
    scale = StandardScaler().fit(mat.iloc[train])
    return np.clip(scale.transform(mat), -3.5, 3.5).astype("float32")
