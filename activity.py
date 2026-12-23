import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from kairos_outreach.data import load_pairs, load_profile
from signals import clean


def background(root, author):
    prof = load_profile(author, root)
    jobs = prof.get("fullPositions") or prof.get("position") or []
    jobs = [j for j in jobs if isinstance(j, dict)]
    role = jobs[0] if jobs else {}

    def year(job, key):
        return (job.get(key) or {}).get("year") or 0

    completed = [
        year(j, "end") - year(j, "start") for j in jobs if year(j, "end") >= year(j, "start") > 1900
    ]
    years = [year(j, "start") for j in jobs if year(j, "start") > 1900]
    size = re.findall(r"\d+", str(role.get("companyStaffCountRange", "")).replace(",", ""))
    title = clean(role.get("title")) + " " + clean(prof.get("headline"))
    words = clean(prof.get("summary")).split()
    row = dict(
        staff_floor=int(size[0]) if size else np.nan,
        tenure=np.median(completed) if completed else np.nan,
        career_span=max(years) - min(years) if years else np.nan,
        job_detail=len(clean(role.get("description"))),
        awards=len(prof.get("honors") or []),
        pubs=len(prof.get("publications") or []),
        english=int((prof.get("primaryLocale") or {}).get("language") == "en"),
        founder=int(bool(re.search(r"\b(founder|owner|ceo|entrepreneur|cofounder)\b", title))),
        commercial=int(
            bool(re.search(r"\b(sales|growth|marketing|business|partnerships)\b", title))
        ),
        technical=int(
            bool(re.search(r"\b(data|engineer|engineering|developer|technical)\b", title))
        ),
        first_person=sum(w in {"we", "i", "my", "our", "me"} for w in words) / max(1, len(words)),
    )
    feed = json.loads((Path(root) / "posts" / f"{author}.json").read_text(encoding="utf-8"))
    own = [
        p
        for p in feed["posts"]
        if isinstance(p.get("author"), dict)
        and p["author"].get("code") == author
        and p.get("postedDateTimestamp")
    ]
    if own:
        own.sort(key=lambda p: p["postedDateTimestamp"], reverse=True)
        days = np.array([p["postedDateTimestamp"] for p in own]) / 86400000
        gaps = -np.diff(days)
        reacts = np.array([p.get("totalReactionCount") or 0 for p in own])
        comments = np.array([p.get("commentsCount") or 0 for p in own])
        row.update(
            span=days[0] - days[-1],
            active_days=len(np.unique(days.astype(int))),
            last_month=(days >= days[0] - 30).sum(),
            last_quarter=(days >= days[0] - 90).sum(),
            gap=np.median(gaps) if len(gaps) else np.nan,
            engagement=np.log1p(reacts[:5]).mean(),
            recent_comments=np.log1p(comments[:5]).mean(),
            comment_ratio=(comments.sum() + 1) / (reacts.sum() + 10),
            silent_share=(reacts == 0).mean(),
        )
    return row


def activity(base, root):
    people = base.loc[base.has_profile.eq(1), "person"].unique()
    people_df = pd.DataFrame.from_dict({a: background(root, a) for a in people}, orient="index")
    out = base[["person"]].join(people_df, on="person").drop(columns="person")
    leads = load_pairs(root).set_index("pair").loc[base.pair].reset_index()
    for pattern, key in [
        (r"\b(founder|owner|ceo|cofounder)\b", "ownership"),
        (r"\b(marketing|sales|growth|business|partnerships)\b", "commercial_role"),
        (r"\b(engineer|developer|technical|engineering|data)\b", "technical_role"),
    ]:
        out[key] = (
            leads.lead_title.str.lower()
            .str.contains(pattern.replace("(", "(?:"), regex=True)
            .astype(int)
        )
    out["follower_ratio"] = out.engagement - base.followers_log
    out["missing_posts"] = base.n_posts_with_reposts.isna().astype(int)
    return out
