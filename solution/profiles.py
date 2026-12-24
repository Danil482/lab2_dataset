"""Extract each recipient's profile once, then join it to the contact list."""

import re

import numpy as np
import pandas as pd

from kairos_outreach.data import load_profile
from .contacts import clean, tokens


def job_data(profile):
    """Current means open-ended in the snapshot, which can postdate the campaign."""
    jobs = profile.get("fullPositions") or profile.get("position") or []
    current = [j for j in jobs if not (j.get("end") or {}).get("year")]
    job = current[0] if current else {}
    size = re.match(r"^\s*(\d+)", str(job.get("companyStaffCountRange") or ""))
    return (
        {
            "open_positions": len(current),
            "staff_lower_bound": float(size[1]) if size else np.nan,
            "creator": int(bool(profile.get("isCreator"))),
        },
        clean(job.get("title")),
        clean(job.get("companyIndustry")),
        clean((profile.get("geo") or {}).get("countryCode")),
    )


def job_history(profile):
    """Describe job starts and role descriptions, without using employer names."""
    jobs = profile.get("fullPositions") or profile.get("position") or []
    active = [job for job in jobs if not (job.get("end") or {}).get("year")]

    def years(items):
        starts = [(job.get("start") or {}).get("year") or 0 for job in items]
        return [s for s in starts if 1940 <= s <= 2026]

    def length(items):
        return np.log1p(sum(len(job.get("description") or "") for job in items)) / 3

    all_starts, open_starts = years(jobs), years(active)
    return {
        "career_span": (2026 - min(all_starts)) / 10 if all_starts else np.nan,
        "current_tenure": np.log1p(2026 - max(open_starts)) if open_starts else np.nan,
        "dated_positions": np.log1p(len(all_starts)),
        "dated_open_role": int(bool(open_starts)),
        "open_role_description": length(active),
        "all_descriptions": length(jobs),
        "recent_starts": np.log1p(sum(year >= 2023 for year in all_starts)),
    }


def profile_features(profile):
    """Snapshot fields are allowed here. The snapshot can postdate the outreach."""

    def count(k):
        return np.log1p(len(profile.get(k) or []))

    job, position, industry, country = job_data(profile)
    audience = np.log1p(profile.get("followers") or 0)
    f = float(np.clip(audience, 3.9, 9.5))
    values = dict(
        profile=1.0,
        audience=f - 7.2,
        small=min(f - 6.4, 0),
        missing_count=float(profile.get("followers") is None),
        skills=count("skills"),
        jobs=np.log1p(len(profile.get("fullPositions") or profile.get("position") or [])),
        education=count("educations"),
        languages=count("languages"),
        headline=np.log1p(len(profile.get("headline") or "")) / 3,
        summary=np.log1p(len(profile.get("summary") or "")) / 4,
        premium=int(bool(profile.get("isPremium"))),
        creator=job["creator"],
        positions=np.log1p(job["open_positions"]),
        staff=np.log1p(job["staff_lower_bound"]) / 3,
        **job_history(profile),
    )
    return values, position, industry, country


LEVELS = (
    (4, r"\b(?:founder|owner|chief|ceo|cto|cro|coo|cfo|cmo|president|partner|vp)\b"),
    (3, r"\b(?:director|head|principal|vice president)\b"),
    (2, r"\b(?:lead|senior|manager|supervisor)\b"),
    (0, r"\b(?:intern|trainee|student|apprentice|junior)\b"),
)


def level(title):
    text = clean(title)
    if not text:
        return np.nan
    return next((score for score, pattern in LEVELS if re.search(pattern, text)), 1)


def profile_measures(p):
    """Proxy outcomes, independent of campaigns, sender, reply and person IDs."""
    jobs = p.get("fullPositions") or p.get("position") or []
    dated = []
    for job in jobs:
        start = job.get("start") or {}
        year = start.get("year") or 0
        if not (1940 <= year <= 2026):
            continue
        month = min(12, max(1, start.get("month") or 1))
        rank = level(job.get("title"))
        dated.append((year + (month - 1) / 12.0, rank))
    dated.sort(key=lambda t: t[0])
    ranks = [(t, r) for t, r in dated if np.isfinite(r)]
    seniority = ranks[-1][1] if ranks else np.nan
    rise = mobility = np.nan
    if len(ranks) >= 2 and ranks[-1][0] > ranks[0][0]:
        # Rate of change of role labels, without assuming internal promotions.
        rise = (ranks[-1][1] - ranks[0][1]) / (3.0 + ranks[-1][0] - ranks[0][0]) * 5.0
    if dated:
        mobility = np.log1p(5.0 * (len(dated) - 1) / (3.0 + dated[-1][0] - dated[0][0]))
    fields = (
        "headline",
        "summary",
        "skills",
        "languages",
        "educations",
        "certifications",
        "volunteering",
        "courses",
        "honors",
        "projects",
        "publications",
    )
    sections = sum(bool(p.get(key)) for key in fields) / len(fields)
    desc = [clean(j.get("description")) for j in jobs]
    summary = clean(p.get("summary"))
    detail = (np.log1p(len(summary)) + np.log1p(sum(map(len, desc)) / max(1, len(desc)))) / 5.0
    skills = p.get("skills") or []
    counts = [s.get("endorsementsCount") for s in skills if isinstance(s, dict)]
    positive = [c for c in counts if isinstance(c, (int, float)) and c > 0]
    # Null counters may mean missing, not zero. Measure observed support only.
    return dict(
        seniority=seniority,
        rise=rise,
        mobility=mobility,
        sections=sections,
        detail=detail,
        skill_count=np.log1p(len(skills)),
        endorsed=np.log1p(sum(positive)) if positive else np.nan,
        depth=np.log1p(max(positive)) if positive else np.nan,
        breadth=len(positive) / len(skills) if positive else np.nan,
    )


def profession(profile):
    jobs = profile.get("fullPositions") or profile.get("position") or []
    active = [j for j in jobs if not (j.get("end") or {}).get("year")]
    titles = [j.get(k) for j in active for k in ("title", "companyIndustry")]
    skills = [s.get("name") if isinstance(s, dict) else s for s in profile.get("skills") or []]

    def join(items):
        return " ".join(filter(None, map(clean, items)))

    return join([profile.get("headline"), *titles]), join(skills)


def read_profiles(root, data):
    records = {}
    for person in data.keys.person.unique():
        if (root / "authors" / (person + ".json")).is_file():
            profile = load_profile(person, root)
            if profile.get("author", person) != person:
                raise ValueError("Wrong profile owner")
            records[person] = (
                profile_features(profile),
                profession(profile),
                profile_measures(profile),
            )

    missing = (({"profile": 0.0}, "", "", ""), ("", ""), {})
    rows, categories, docs, measures = [], [], [], []
    for person, role in zip(data.keys.person, data.text.role):
        info, text, stats = records.get(person, missing)
        values, position, industry, country = info
        a, b = tokens(role), tokens(position)
        agreement = len(a & b) / len(a) if a and b else np.nan
        rows.append(dict(**values, title_agreement=agreement))
        categories.append((industry, country))
        docs.append(text)
        measures.append(stats)

    numeric = pd.DataFrame(rows, dtype=float)
    cats = pd.DataFrame(categories, columns=["industry", "country"])
    texts = pd.DataFrame(docs, columns=["now", "skill"])
    values = pd.DataFrame(measures, dtype=float)
    n = data.numeric
    values["posts"] = n.volume.where(numeric.profile == 1)
    values["pace"] = n.frequency.where(n.present == 1)
    values["writing"] = n.length.where(n.present == 1)
    return (numeric, cats), texts, values
