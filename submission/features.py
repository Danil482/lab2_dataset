"""Features computed from the release. No identifiers as predictors."""

from pathlib import Path
import re
import numpy as np
import pandas as pd
from kairos_outreach.data import load_profile, load_posts, load_pairs
from kairos_outreach.features import build

ROOT = Path("results/ml")


def profile(a):
    p = load_profile(a)
    jobs = p.get("fullPositions") or p.get("position") or []
    starts = [(q.get("start") or {}).get("year") for q in jobs]
    years = [v for v in starts if v and 1940 <= v <= 2026]
    return dict(
        raw=p.get("followers"),
        span=max(years) - min(years) if years else np.nan,
        roles=len(set(q.get("title") for q in jobs)),
        industries=len(
            set(str(q.get("companyIndustry")) for q in jobs if q.get("companyIndustry"))
        ),
        certificates=sum(bool(s.get("passedSkillAssessment")) for s in p.get("skills") or []),
        locales=len(p.get("supportedLocales") or []),
        honors=len(p.get("honors") or []),
        volunteering=len(p.get("volunteering") or []),
    )


def tabular():
    b = build()
    pairs = load_pairs()
    assert b.pair.equals(pairs.pair)
    cols = list(b.columns[5:])
    assert len(cols) == 36
    prof = pd.DataFrame.from_dict(
        {a: profile(a) for a in b.person.unique() if a.startswith("AUTHOR_")}, orient="index"
    )
    p = prof.reindex(b.person).reset_index(drop=True)
    b["followers_known"] = np.log1p(p.raw)
    feeds = load_posts()
    own = feeds[feeds.own].sort_values("posted_at").copy()
    own["gap"] = own.groupby("author").posted_at.diff() / 86400000
    agg = own.groupby("author").agg(
        med_rx=("reactions", "median"),
        med_gap=("gap", "median"),
        sd_gap=("gap", "std"),
        sd_length=("text_len", "std"),
        formats=("content_type", "nunique"),
        no_comments=("comments", lambda x: x.eq(0).mean()),
    )
    count = b.person.map(feeds.groupby("author").size()).fillna(0)
    b["all_count"] = count.where(b.has_profile.eq(1))
    b["own_count"] = b.n_own_posts.fillna(0).where(b.has_profile.eq(1))
    b["reposts_only"] = (b.all_count.gt(0) & b.own_count.eq(0)).astype(int)

    def replace(followers, posts):
        sub = {}
        if followers:
            sub["followers_log"] = "followers_known"
        if posts:
            sub.update(n_posts_with_reposts="all_count", n_own_posts="own_count")
        return [sub.get(k, k) for k in cols] + (["reposts_only"] if posts else [])

    sets = dict(
        base=cols,
        followers=replace(True, False),
        posts=replace(False, True),
        fixed=replace(True, True),
    )
    extra = p.drop(columns="raw").join(agg.reindex(b.person).reset_index(drop=True))
    extra["repost_fraction"] = 1 - b.own_count / b.all_count.replace(0, np.nan)
    extra["relative_reactions"] = np.log1p(extra.med_rx) - b.followers_known
    extra["engagement"] = np.log1p(b.comments_mean + b.reposts_mean) - b.followers_known
    extra["activity"] = b.premium * b.followers_known
    extra["skills_per_job"] = b.n_skills / (1 + b.n_positions)
    extra["industry_length"] = pairs.lead_industry.str.len()
    for name, pattern in dict(
        tech="tech|engineer|software|data|developer",
        business="sales|market|business|growth",
        founder="founder|owner|ceo",
        talent="talent|recruit|human resources",
    ).items():
        extra[name] = pairs.lead_title.str.contains(pattern, case=False).astype(int)
    sets["extended"] = sets["fixed"] + list(extra)
    b = b.join(extra)
    print("tabular ready", len(b), len(sets["extended"]), flush=True)
    return b, sets


def words(s):
    return set(re.findall(r"[^\W\d_]{3,}", s.lower()))


def semantic(b, sets):
    z = np.load(ROOT / "vectors.npz", allow_pickle=False)
    assert np.array_equal(z["pair"], b.pair.to_numpy())
    idx = pd.Index(z["person"]).get_indexer(b.person)
    assert idx.min() >= 0
    msg = z["msg"]
    texts = list(map(words, z["messages"]))
    lex, dense = [], []
    for key in ("bio", "post"):
        x = z[key][idx]
        score = np.einsum("ij,ij->i", x, msg)
        score[(np.linalg.norm(x, axis=1) == 0) | (np.linalg.norm(msg, axis=1) == 0)] = np.nan
        b[key + "_cos"] = score
        dense.append(key + "_cos")
        vocab = list(map(words, z[key + "s"]))
        b[key + "_jac"] = [
            len(vocab[i] & s) / len(vocab[i] | s) if vocab[i] and s else np.nan
            for i, s in zip(idx, texts)
        ]
        lex.append(key + "_jac")
    sets["lexical"] = sets["extended"] + lex
    sets["dense"] = sets["extended"] + dense
    sets["hybrid"] = sets["extended"] + lex + dense
    print("coverage", b.loc[b.split.eq("train"), dense].notna().mean())
    return b, sets
