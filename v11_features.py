"""V11 features for Kairos Outreach. Campaign statistics depend only on fit rows."""
import json
import re
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack

from kairos_outreach.data import DATA_DIR, load_pairs, load_profile
from kairos_outreach.features import build

START = perf_counter()


def log(msg):
    print(f"[{perf_counter() - START:6.1f}s] {msg}", flush=True)


def clean(text):
    return re.sub(r"⟨[^⟩]+⟩|https?://\S+", " ", text or "").lower().strip()


def profile(person):
    p = load_profile(person)
    jobs = p.get("fullPositions") or p.get("position") or []
    current, starts = [], []
    for job in jobs:
        year = (job.get("start") or {}).get("year") or 0
        if 1950 <= year <= 2026:
            starts.append(year)
        if not (job.get("end") or {}).get("year") and job.get("title"):
            current.append(clean(job["title"]))
    headline = clean(p.get("headline"))
    role = " ".join(current) or headline
    skills = [s for s in p.get("skills") or [] if isinstance(s, dict)]
    votes = sum(s.get("endorsementsCount") or 0 for s in skills)
    fields = ["summary", "headline", "educations", "languages", "certifications",
              "volunteering", "honors", "projects", "publications", "skills"]
    size = str(jobs[0].get("companyStaffCountRange") or "") if jobs else ""
    match = re.search(r"\d+", size.replace(",", ""))
    path = DATA_DIR / "posts" / f"{person}.json"
    feed = json.loads(path.read_text(encoding="utf-8"))["posts"] if path.exists() else []
    own = [a for a in feed if isinstance(a.get("author"), dict) and a["author"].get("code") == person
           and not a.get("reposted") and not a.get("resharedPost")]
    dates = {}
    for kind, posts in (("feed", feed), ("own", own)):
        days = sorted([a["postedDateTimestamp"]/86400000 for a in posts
                       if a.get("postedDateTimestamp")], reverse=True)
        for label, pos in [("latest", 0), ("third", 2), ("tenth", 9), ("oldest", -1)]:
            dates[kind + "_" + label] = days[pos] if days and len(days) > pos else np.nan
    count = len(own)
    bio = " ".join([role, headline, *[clean(s.get("name")) for s in skills], clean(p.get("summary"))])
    titles = " ".join(clean(j.get("title")) for j in jobs[:4])
    sector = clean(jobs[0].get("companyIndustry")) if jobs else ""
    return dict(**dates, career=titles + " " + sector, bio=" ".join(bio.split()), size=int(match[0]) if match else 0,
                years=2026-min(starts) if starts else 0, depth=sum(bool(p.get(k)) for k in fields),
                senior=int(bool(re.search(r"\b(ceo|chief|head|founder|owner|partner|director|vp)\b", role))),
                owner=int(bool(re.search(r"\b(owner|founder|managing director|president|partner|ceo)\b", role))),
                votes=np.log1p(votes), activity=np.log1p(count), originals=count,
                contact=int(any(tag in (p.get("summary") or "") for tag in ("⟨EMAIL⟩", "⟨PHONE⟩"))))


def read_data():
    log("Reading the official baseline features")
    df = build().reset_index(drop=True)
    base = df.drop(columns=["pair", "person", "campaign", "split", "label"])
    people = df.loc[df.has_profile == 1, "person"].unique()
    rows, start = {}, perf_counter()
    for i, person in enumerate(people, 1):
        rows[person] = profile(person)
        if i % 1000 == 0 or i == len(people):
            log(f"Profiles {i}/{len(people)} | ETA {(perf_counter()-start)*(len(people)-i)/i:.0f}s")
    df = df.join(pd.DataFrame.from_dict(rows, orient="index"), on="person")
    leads = load_pairs().set_index("pair")
    df = df.join(leads[["first_channel", "lead_email", "lead_title", "lead_industry"]], on="pair")
    df["career"] = df.career.fillna("") + " " + df.lead_title + " " + df.lead_industry
    return df, base


def list_features(d, fit):
    t, i, c, e = d.has_title, d.has_industry, d.has_country, d.first_email
    missing = 1 - d.has_profile
    x = d[["first_linkedin_message", "first_linkedin_invite", "first_step", "has_title",
           "title_len", "title_manager", "title_senior", "has_country", "has_industry",
           "has_profile", "email_none", "email_free"]].copy()
    x["email_title"], x["email_country"], x["email_ind"] = e*t, e*c, e*i
    x["country_title"], x["country_ind"], x["industry_title"] = c*t, c*i, i*t
    x["title_missing"], x["industry_missing"] = t*missing, i*missing
    x["email_missing"], x["free_missing"] = e*missing, d.email_free*missing
    # Three availability bits define eight list formats. Learn their effects by channel.
    key = (4*t + 2*c + i).astype(int).astype(str) + "_" + d.first_channel
    levels = sorted(key.loc[fit].unique())
    for level in levels:
        x["format_" + level] = key.eq(level).astype(float)
    ref = d.loc[fit].groupby("campaign")
    x["log_size"] = np.log1p(d.campaign.map(ref.size()).fillna(0))
    for col in ["has_title", "has_industry", "has_country", "has_profile", "email_free", "first_email"]:
        x["size_" + col] = (x.log_size - 6)*d[col]
        x["share_" + col] = d[col]*d.campaign.map(ref[col].mean()).fillna(.5)
    return x


def indicator(key, fit):
    values = key.to_numpy().reshape(-1, 1)
    encoder = OneHotEncoder(handle_unknown="ignore").fit(values[fit])
    return encoder.transform(values)


def list_offsets(d, fit):
    # All coefficients are regularized jointly. A previously unseen group gets offset zero.
    bits = (4*d.has_title + 2*d.has_country + d.has_industry).astype(int).astype(str)
    form = d.first_channel + "_" + bits
    email = d.lead_email + "_" + form
    detail = email + "_" + d.has_profile.astype(int).astype(str)
    keys = [d.campaign + "_" + form, d.campaign + "_" + detail, email]
    # Block scales determine relative shrinkage under the common L2 penalty.
    return hstack([scale * indicator(key, fit) for key, scale in zip(keys, [3, 4, 4])], format="csr")


def profile_features(d):
    x = d[["followers_log", "n_positions", "n_skills", "n_schools", "n_languages",
           "premium", "headline_len", "summary_len", "activity", "votes", "depth",
           "senior", "years", "contact", "size"]].copy()
    f = d.followers_log.replace(0, np.nan)
    x["followers_log"] = f
    x["missing_followers"] = (d.followers_log == 0).astype(float)
    x["engagement"] = d.reactions_log_mean - f
    x["discussion"] = np.log1p(d.comments_mean) - d.reactions_log_mean
    x["post_depth"] = d.activity / (1 + d.depth)
    x["active"] = d.n_posts_with_reposts.notna().astype(float)
    x["share_original"] = d.originals / d.n_posts_with_reposts
    x["small"], x["large"] = (6-f).clip(lower=0), (f-8).clip(lower=0)
    x["linkedin_reach"] = (1-d.first_email)*(f-7)
    for col in ["email_free", "has_industry", "has_country", "has_title"]:
        x["reach_" + col] = d[col]*(f-7)
    x["owner"] = d.owner.fillna(0)
    return x.join(d[["n_own_posts", "reactions_log_mean", "reactions_log_max", "comments_mean",
                     "n_posts_with_reposts", "posts_per_30_days", "text_len_mean"]])


def percentiles(d, fit):
    def counts(ref, query):
        ref = np.sort(ref[np.isfinite(ref)])
        mid = (np.searchsorted(ref, query, "left") + np.searchsorted(ref, query, "right"))/2
        return mid, len(ref)

    result = pd.DataFrame(index=d.index)
    for col in ["followers_log", "n_positions", "n_skills", "summary_len", "n_posts_with_reposts"]:
        v = d[col].to_numpy()
        total, n = counts(v[fit], v)
        prior = total / max(1, n)
        pct = prior.copy()
        for ids in d.groupby("campaign").groups.values():
            hits, size = counts(v[ids.intersection(fit)], v[ids])
            # Shrink the estimate towards the overall training distribution for small campaigns.
            pct[ids] = (hits + 30*prior[ids]) / (size+30)
        result["pct_" + col] = np.where(np.isfinite(v), pct - .5, 0)
    return result


def recency(d, fit):
    # Reference activity date, not the (unknown) send date. Use only training recipients.
    cols = [s + "_" + k for s in ["feed", "own"] for k in ["latest", "third", "tenth", "oldest"]]
    reference = d.loc[fit].groupby("campaign").feed_latest.quantile(.90)
    days = d[cols].rsub(d.campaign.map(reference), axis=0)
    return np.log1p(days.clip(lower=0)).add_prefix("gap_")


def list_recency(d, fit):
    # A different contact list can have a different activity window even in the same campaign.
    ref = d.loc[fit]
    key = d.campaign + "_" + d.has_industry.astype(int).astype(str)
    grouped = ref.feed_latest.groupby(key.loc[fit])
    q = grouped.quantile(.90).where(grouped.count() >= 15)
    fallback = d.campaign.map(ref.groupby("campaign").feed_latest.quantile(.90))
    cutoff = key.map(q).fillna(fallback)
    cols = ["feed_latest", "feed_third", "feed_tenth", "own_latest"]
    gap = d[cols].rsub(cutoff, axis=0)
    return np.log1p(gap.clip(lower=0)).add_prefix("list_gap_")


def encode_text(series, fit):
    text = series.fillna("")
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5,
                            max_features=4000, sublinear_tf=True)
    tfidf.fit(text.loc[fit].drop_duplicates())
    code, docs = pd.factorize(text)
    return tfidf.transform(docs)[code]
