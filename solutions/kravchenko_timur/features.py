import json
import re
from html import unescape

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from kairos_outreach.data import load_people, load_profile

REDACTED = re.compile(
    r"⟨[^⟨⟩]*⟩|〈[^〈〉]*〉|</?[a-z][^<>]*>"
    r"|\b(?:author|lead|pair|campaign|person|org|company|post)[_-]\d+\b"
    r"|\b(?:https?://|www\.|urn:)\S+|\b[\w.+-]+@[\w.-]+\.\w+",
    re.IGNORECASE,
)
CATEGORIES = ["lead_country", "lead_industry", "country", "language", "sector"]


def clean(value, limit=450):
    if not isinstance(value, str):
        return ""
    return " ".join(REDACTED.sub(" ", unescape(value)).lower().split())[:limit]


def join(parts):
    return " ".join(dict.fromkeys(part for part in parts if part))


def profile_text(profile, positions):
    jobs = positions[:8]
    schools = (profile.get("educations") or [])[:3]
    roles = join([clean(profile.get("headline")), *(clean(job.get("title")) for job in jobs)])
    context = join(
        [
            clean((profile.get("geo") or {}).get("country")),
            *(clean(job.get("companyIndustry")) for job in jobs),
            *(clean(school.get("fieldOfStudy")) for school in schools),
            *(clean(school.get("degree")) for school in schools),
            *(clean(skill.get("name")) for skill in (profile.get("skills") or [])[:24]),
            *(clean(lang.get("name")) for lang in profile.get("languages") or []),
        ]
    )
    bio = join(
        [
            clean(profile.get("summary"), 900),
            *(clean(job.get("description"), 350) for job in jobs[:2]),
        ]
    )
    return roles, context, bio


def recipients(data, pairs):
    people = load_people(data)
    authors = people.loc[people.has_profile & people.person.isin(pairs.person), "person"]
    profiles, own_posts = {}, set()
    for person in authors:
        profile = load_profile(person, data)
        positions = profile.get("fullPositions") or profile.get("position") or []
        job = (profile.get("fullPositions") or [{}])[0]
        path = data / "posts" / f"{person}.json"
        posts = json.loads(path.read_text(encoding="utf-8"))["posts"] if path.exists() else []
        own = [p["urn"] for p in posts if (p.get("author") or {}).get("code") == person]
        own_posts.update((person, post) for post in own)
        roles, context, bio = profile_text(profile, positions)
        profiles[person] = {
            "followers": np.log1p(profile.get("followers") or 0),
            "premium": int(bool(profile.get("isPremium"))),
            "skills": len(profile.get("skills") or []),
            "summary": len(profile.get("summary") or ""),
            "positions": len(positions),
            "posts": len(own),
            "country": (profile.get("geo") or {}).get("countryCode"),
            "language": (profile.get("primaryLocale") or {}).get("language"),
            "sector": str(job.get("companyIndustry") or ""),
            "roles": roles,
            "context": context,
            "bio": bio,
        }
    frame = pairs.join(pd.DataFrame.from_dict(profiles, orient="index"), on="person")
    frame["has_profile"] = frame.person.isin(authors)
    for field in ("title", "country", "industry"):
        frame[f"has_{field}"] = frame[f"lead_{field}"].str.strip().ne("")
    for field in ("country", "language", "sector", "roles", "context", "bio"):
        frame[field] = frame[field].fillna("")
    frame["roles"] = [
        join([clean(title), roles]) for title, roles in zip(frame.lead_title, frame.roles)
    ]
    frame["context"] = [
        join([clean(industry), clean(country), context])
        for industry, country, context in zip(
            frame.lead_industry, frame.lead_country, frame.context
        )
    ]
    return frame, own_posts


def text_scores(train, score, y):
    x, z = [], []
    for column, order, limit, weight in (
        ("roles", 2, 14000, 1.0),
        ("context", 1, 9000, 0.9),
        ("bio", 1, 12000, 0.65),
    ):
        vectorizer = TfidfVectorizer(
            lowercase=False,
            ngram_range=(1, order),
            token_pattern=r"(?u)\b[^\W\d_][^\W_]+\b",
            min_df=2,
            max_features=limit,
            sublinear_tf=True,
            dtype=np.float32,
        )
        x.append(vectorizer.fit_transform(train[column]) * weight)
        z.append(vectorizer.transform(score[column]) * weight)
    model = LogisticRegression(solver="saga", tol=1e-3, random_state=42)
    model.fit(hstack(x, format="csr"), y)
    return model.decision_function(hstack(z, format="csr"))


def numeric(frame, sizes):
    x = pd.DataFrame(index=frame.index)
    x["email"] = frame.first_channel.eq("email")
    x["message"] = frame.first_channel.eq("linkedin_message")
    x["step"] = pd.to_numeric(frame.first_step, errors="coerce")
    for col in ("has_profile", "has_title", "has_industry", "has_country"):
        x[col] = frame[col]
    x["free"] = frame.lead_email.eq("free")
    x["none"] = frame.lead_email.eq("none")
    x["premium"] = frame.premium
    x["unknown_count"] = frame.followers.eq(0)
    x["audience"] = frame.followers.where(frame.followers > 0).clip(4, 10)
    for col in ("skills", "summary", "positions", "posts"):
        x[col] = np.log1p(frame[col].fillna(0))
    x["large"] = frame.campaign.map(sizes).gt(1000)
    for col in ("has_title", "has_industry", "has_country", "has_profile", "free"):
        x[f"large_{col}"] = x[col] & x.large
    return x.astype(float)


def frequencies(train, score, transfer):
    result = [pd.DataFrame(index=frame.index) for frame in (train, score)]
    sizes = train.campaign.value_counts()
    for name, fields in {
        "completeness": ["has_country", "has_industry", "lead_email"],
        "region": ["lead_country", "lead_email"],
        "industry": ["lead_industry", "lead_email"],
    }.items():
        counts = train.groupby(["campaign", *fields]).size()
        pooled = train.groupby(fields).size()
        for frame, output in zip((train, score), result):
            local = counts.reindex(
                pd.MultiIndex.from_frame(frame[["campaign", *fields]]), fill_value=0
            ).to_numpy()
            total = pooled.reindex(pd.MultiIndex.from_frame(frame[fields]), fill_value=0).to_numpy()
            size = frame.campaign.map(sizes).fillna(0).to_numpy()
            if transfer:
                share = (total - local + 0.1) / (len(train) - size + 1)
            else:
                share = (local + 0.1 + 20 * total / len(train)) / (size + 20)
            output[name] = np.log(share)
    return result


def matrices(train, score, extra=None, linear=False):
    sizes = train.campaign.value_counts()
    x, z = numeric(train, sizes), numeric(score, sizes)
    if extra is not None:
        x, z = x.join(extra[0]), z.join(extra[1])
    x, z = x.to_numpy(dtype=np.float32), z.to_numpy(dtype=np.float32)
    if linear:
        scaler = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
        )
        x = scaler.fit_transform(x).clip(-5, 5).astype(float)
        z = scaler.transform(z).clip(-5, 5).astype(float)
    encoder = OneHotEncoder(
        handle_unknown="ignore", min_frequency=60, sparse_output=False, dtype=np.float32
    )
    return (
        np.column_stack([x, encoder.fit_transform(train[CATEGORIES])]),
        np.column_stack([z, encoder.transform(score[CATEGORIES])]),
    )
