import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, normalize

from kairos_outreach.data import load_pairs, load_posts, load_profile, load_sequences
from kairos_outreach.features import build

CARD = ["has_title", "has_country", "has_industry"]


def role_level(text):
    senior = (r"(?i)\b(?:founder|co.?founder|owner|ceo|president|entrepreneur|partner|"
              r"coo|cfo|cto|cmo|chief|executive)\b")
    manager = r"(?i)\b(?:director|head|manager|lead|vp|vice president|supervisor|principal)\b"
    return np.maximum(2 * text.str.contains(senior), text.str.contains(manager).astype(int))


def job_words(text):
    words = re.findall(r"\b\w{3,}\b", re.sub(r"⟨[^⟩]*⟩", " ", text).lower())
    return set(words)


def positions(profile):
    current, past = set(), set()
    for job in profile.get("fullPositions") or profile.get("position") or []:
        if not isinstance(job, dict) or not job.get("title") or "end" not in job:
            continue
        end = job["end"] or {}
        if end.get("year"):
            past.update(job_words(job["title"]))
        elif not end.get("month"):
            current.update(job_words(job["title"]))
    return current, past


def matches_past(title, jobs):
    current, past = jobs
    words = job_words(title)
    return bool(current and past and len(words & past) > len(words & current))


def load(data, split):
    rows = load_pairs(data)
    parts = json.loads((data / "split.json").read_text())["parts"]
    for part in ("train", "val", "test"):
        if set(rows.loc[rows.split.eq(part), "person"]) != set(parts[part]):
            raise ValueError("Unexpected person split")
    if rows.groupby("person").split.nunique().max() > 1 or rows.duplicated(["person", "campaign"]).any():
        raise ValueError("Check contacts and split")
    rows = rows[rows.split.isin(["train", split])].reset_index(drop=True)
    base = build(data).set_index("pair").loc[rows.pair].reset_index(drop=True)
    posts = load_posts(data)
    dates = pd.to_numeric(posts.posted_at, errors="coerce").groupby(posts.author).max()
    base["recent"] = rows.person.map(dates.where(dates > 0)) / 86_400_000
    own = posts[posts.own]
    discussed = own.comments.ge(2).groupby(own.author).sum()
    base["discussed"] = rows.person.map(discussed) / (base.n_own_posts + 3)
    days = pd.to_numeric(own.posted_at, errors="coerce") / 86_400_000
    days = days[days > 0].sort_values()
    history = days.groupby(own.author)
    span = history.max() - history.min()
    base["post_rate"] = rows.person.map(np.log1p(30 * history.size() / (span + 7)))
    base["interval"] = rows.person.map(np.log1p(history.diff().groupby(own.author).median()))
    steps = load_sequences(data)
    text = steps.subject.fillna("") + " " + steps.text.fillna("")
    plans = text.str.replace(r"⟨[^⟩]*⟩", " ", regex=True).groupby(steps.pair).agg(" ".join)
    base["plan"] = rows.pair.map(plans).fillna("")
    keys = ["pair", "step", "channel"]
    sizes = steps.assign(size=text.str.strip().str.len()).drop_duplicates(keys).set_index(keys)["size"]
    contact = pd.MultiIndex.from_arrays([rows.pair, pd.to_numeric(rows.first_step), rows.first_channel])
    base["first_length"] = np.log1p(sizes.reindex(contact).to_numpy())
    profiles = {}
    headlines = {}
    jobs = {}
    for person in rows.loc[base.has_profile.eq(1), "person"].unique():
        profile = load_profile(person, data)
        jobs[person] = positions(profile)
        headlines[person] = profile.get("headline") or ""
        profiles[person] = " ".join(profile.get(k) or "" for k in ("headline", "summary"))
    headline = rows.person.map(headlines).fillna("").str.replace(r"⟨[^⟩]*⟩", " ", regex=True)
    senior = (r"(?i)\b(?:founder|co.?founder|owner|ceo|cto|chief|president|manager|partner|director|"
              r"head|vp|vice president|principal|entrepreneur|investor)\b")
    base["senior"] = headline.str.contains(senior).astype(float)
    title = rows.lead_title.str.replace(r"⟨[^⟩]*⟩", " ", regex=True)
    title = title.str.replace(r"\s+", " ", regex=True).str.strip()
    head = headline.str.replace(r"\s+", " ", regex=True).str.strip()
    both = base.has_title.eq(1) & head.ne("")
    base["role_conflict"] = (both & role_level(title).ne(role_level(head))).astype(float)
    base["past_match"] = [matches_past(name, jobs.get(person, (set(), set())))
                          for name, person in zip(title, rows.person, strict=True)]
    profile_text = rows.person.map(profiles).fillna("")
    terms = r"(?i)\b(?:engineering|software|developer|product|technology)\b"
    base["tech"] = profile_text.str.contains(terms).astype(float)
    bio = rows.lead_title + " " + rows.lead_industry + " " + profile_text.str[:1200]
    base["bio"] = bio.str.replace(r"⟨[^⟩]*⟩", " ", regex=True)
    return rows, base.drop(columns=["label", "split", "person", "campaign"])


def text_similarity(rows, base, train, tfidf):
    vectors = tfidf.transform(base.bio)
    plans = tfidf.transform(base.plan)
    match = np.zeros(len(rows))
    result = np.zeros(len(rows))
    email = rows.first_channel.eq("email").to_numpy()
    for group in rows.groupby("campaign").indices.values():
        members = group[train[group]]
        if not len(members):
            continue
        common = np.asarray((plans[members] > 0).sum(axis=0)).ravel()
        personal = normalize(plans[group].multiply(len(members) - common))
        match[group] = np.asarray(vectors[group].multiply(personal).sum(axis=1)).ravel()

        group = group[email[group]]
        reference = group[train[group]]
        if not len(reference):
            continue
        scores = cosine_similarity(vectors[group], vectors[reference])
        scores[train[group], np.arange(len(reference))] = 0
        result[group] = scores.sum(axis=1) / (len(reference) - train[group] + 1)
    return result, match


def percentile(rows, values, train):
    result = np.zeros(len(rows))
    for group in rows.groupby("campaign").indices.values():
        reference = np.sort(values[group[train[group]]])
        if len(reference) < 3:
            continue
        left = reference.searchsorted(values[group])
        right = reference.searchsorted(values[group], side="right") - train[group]
        count = len(reference) - train[group]
        result[group] = (left + right + 1) / (2 * count + 2)
    return result


def features(rows, base, train, tfidf):
    x = base[["first_email", "first_linkedin_invite", "has_title", "has_industry", "has_country",
              "has_profile", "followers_log", "email_corporate", "email_free"]].copy()
    x["shared_length"] = base.first_length
    x["shared_role_conflict"] = base.role_conflict
    x["shared_past_match"] = base.past_match.astype(float)
    x["shared_rate"] = base.post_rate
    x["shared_interval"] = base.interval
    x["mail_discussed"] = base.discussed
    x["comments"] = np.log1p(base.comments_mean)
    x["own"] = base.n_own_posts.notna().astype(float)
    x["share"] = base.n_own_posts / (base.n_posts_with_reposts + 1)
    x["discussion"] = x.comments - base.reactions_log_mean
    dates = base.recent[train].groupby(rows.campaign[train])
    limit = rows.campaign.map(dates.quantile(.9).where(dates.count() >= 8))
    x["active"] = base.recent.notna().astype(float)
    for name, anchor in [("age", base.recent[train].median()), ("gap", limit)]:
        delta = anchor - base.recent
        x[name] = np.sign(delta) * np.log1p(abs(delta))

    contact = rows[["campaign", "first_channel", "lead_email", "first_step"]].copy()
    contact[CARD] = x[CARD]
    counted = pd.Series(train.astype(int), index=rows.index)
    total = counted.groupby(rows.campaign).transform("sum") - counted
    same = counted.groupby([contact[key] for key in contact]).transform("sum") - counted
    x["frequency"] = np.log((same + 1) / (total + 1))

    x["similarity"], x["shared_match"] = text_similarity(rows, base, train, tfidf)
    x["shared_reach"] = x.followers_log.fillna(0).clip(6, 8)
    x["shared_premium"] = base.premium

    def rank(column):
        return percentile(rows, base[column].fillna(-1).to_numpy(), train)

    skills = rank("n_skills")
    experience = (rank("n_positions") + skills) / 2
    activity = (rank("n_posts_with_reposts") + rank("reactions_log_mean")) / 2
    reach = (x.shared_reach - 6) / 2
    impact = (rank("comments_mean") + rank("reactions_log_mean")) / 2
    no_title = 1 - x.has_title
    x["mail_impact"] = no_title * impact
    x["mail_reach"] = no_title * reach
    x["mail_role"] = no_title * base.senior
    x["mail_attention"] = reach * (impact - rank("post_rate"))
    x["li_tech"] = base.tech
    x["li_posts"] = np.log1p(base.n_posts_with_reposts)
    x["li_senior"] = base.title_senior
    x["li_manager"] = base.title_manager
    x["li_author_reach"] = reach * x.own
    x["li_active_reach"] = reach * x.active
    x["shared_skills"] = skills
    x["shared_activity_gap"] = reach * (activity - experience)
    return x.fillna(0)


def examples(rows, values):
    for row, fields in zip(rows.itertuples(), values.to_dict("records"), strict=True):
        item = {f"campaign={row.campaign}": 4}
        for key, value in fields.items():
            if key.startswith("mail_"):
                if row.first_channel == "email":
                    item[key] = value
                continue
            if key.startswith("li_"):
                if row.first_channel != "email":
                    item[f"channel={row.first_channel}/{key}"] = value
                continue
            item[key] = value
            if not key.startswith("shared_"):
                item[f"campaign={row.campaign}/{key}"] = value
            item[f"channel={row.first_channel}/{key}"] = value
        item[f"pattern={row.pattern}"] = 1.5
        item[f"pattern={row.campaign}/{row.pattern}"] = 2
        yield item


def predict(rows, base):
    train = rows.split.eq("train").to_numpy()
    tfidf = TfidfVectorizer(min_df=3, max_features=24000, sublinear_tf=True)
    tfidf.fit(base.bio[train].drop_duplicates())
    x = features(rows, base, train, tfidf)
    scaler = StandardScaler().fit(x[train])
    x = pd.DataFrame(scaler.transform(x).clip(-4, 4), columns=x.columns, index=rows.index)
    rows = rows.copy()
    mask = base[CARD].astype(int).astype(str).agg("".join, axis=1)
    rows["pattern"] = rows.first_channel + "/" + mask
    encoder = DictVectorizer()
    fit = encoder.fit_transform(examples(rows[train], x[train]))
    fit.indices = fit.indices.astype(np.int32)
    fit.indptr = fit.indptr.astype(np.int32)
    query = encoder.transform(examples(rows[~train], x[~train]))
    titles = rows.lead_title + " " + rows.lead_industry
    titles = titles.str.replace(r"⟨[^⟩]*⟩", " ", regex=True)
    linkedin = rows.first_channel.ne("email").to_numpy()
    terms = tfidf.transform(titles).multiply(linkedin[:, None]).tocsr()
    fit = hstack([fit, 3 * terms[train]], format="csr")
    query = hstack([query, 3 * terms[~train]], format="csr")
    model = LogisticRegression(C=0.05, solver="liblinear", max_iter=400, tol=1e-5, random_state=42)
    model.fit(fit, rows.loc[train, "label"])
    return rows.loc[~train, ["pair"]].assign(score=model.decision_function(query))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    scores = predict(*load(args.data, args.split))
    if not scores.pair.is_unique or not np.isfinite(scores.score).all():
        raise ValueError("Invalid prediction")
    output = args.output or Path("results") / f"{args.split}.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    scores.to_csv(output, index=False)
