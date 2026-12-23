"""Profile completeness and consistency features computed from each snapshot alone."""

from pathlib import Path

import numpy as np
import pandas as pd

from kairos_outreach.data import load_profile

from . import features

COLUMNS = [
    "quality_industry_share",
    "quality_title_overlap",
    "quality_school_activities_share",
    "quality_portfolio_log",
    "quality_endorsement_share",
    "quality_honors_log",
]
PORTFOLIO = ("volunteering", "courses", "publications", "honors", "certifications")


def _records(items):
    if isinstance(items, dict):
        return [items]
    return [item for item in items or [] if isinstance(item, dict)]


def fields(profile):
    jobs = _records(profile.get("fullPositions") or profile.get("position"))
    current = next((job for job in jobs if not (job.get("end") or {}).get("year")), {})
    title = set(features._words(current.get("title")))
    headline = set(features._words(profile.get("headline")))
    schools = _records(profile.get("educations"))
    counts = [s.get("endorsementsCount") or 0 for s in _records(profile.get("skills"))]
    return {
        "quality_industry_share": sum(bool(job.get("companyIndustry")) for job in jobs)
        / max(1, len(jobs)),
        "quality_title_overlap": len(title & headline) / max(1, len(title)),
        "quality_school_activities_share": sum(bool(s.get("activities")) for s in schools)
        / max(1, len(schools)),
        "quality_portfolio_log": np.log1p(sum(len(profile.get(k) or []) for k in PORTFOLIO)),
        "quality_endorsement_share": max(counts, default=0) / max(1, sum(counts)),
        "quality_honors_log": np.log1p(len(profile.get("honors") or [])),
    }


def build(data, table, people=None):
    """Return one row per pair. Missing profiles stay missing until scaling."""
    data = Path(data)
    if people is None:
        people = (
            pd.read_csv(data / "pairs.csv", usecols=["pair", "person"])
            .set_index("pair", verify_integrity=True)
            .person
        )
    ids = people.reindex(table.index)
    if not table.index.is_unique or ids.isna().any():
        raise ValueError("Expected one person per pair")
    available = table.base_has_profile.eq(1)
    profiles = {person: fields(load_profile(person, data)) for person in ids[available].unique()}
    frame = pd.DataFrame.from_dict(profiles, orient="index", columns=COLUMNS, dtype=float)
    frame = frame.reindex(ids).set_axis(table.index)
    frame.loc[~available] = np.nan
    return frame
