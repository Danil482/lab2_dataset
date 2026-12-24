import json
import re

import numpy as np
import pandas as pd

from kairos_outreach.data import load_profile


def tokens(text):
    text = re.sub(r"⟨[^⟩]+⟩", " ", str(text or "").lower())
    return set(re.findall(r"[^\W\d_]{2,}", text)) - {"and", "of", "the", "at", "for", "in"}


def role_match(pairs, histories):
    rows = []
    for person, title in zip(pairs.person, pairs.lead_title):
        words = tokens(title)
        if not words or person not in histories:
            rows.append([np.nan] * 5)
            continue

        headline, jobs = histories[person]
        matches = [len(words & job) / len(words | job) for job in jobs] or [0.]
        current = matches[0]
        best = max(matches)
        share = sum(match > 0 for match in matches) / len(matches)
        rows.append([len(words & headline) / len(words), current, best, best - current, share])

    columns = ["headline_fit", "role_fit", "best_fit", "past_fit", "role_share"]
    return pd.DataFrame(rows, columns=columns, index=pairs.index)


def post_stats(posts, person, followers):
    own = [post for post in posts if (post.get("author") or {}).get("code") == person]
    dates = sorted(
        post["postedDateTimestamp"] / 86_400_000
        for post in posts if post.get("postedDateTimestamp")
    )
    reactions = np.array([post.get("totalReactionCount") or 0 for post in own])
    comments = sum(post.get("commentsCount") or 0 for post in own)
    count = max(1, len(own))
    return {
        "posts": len(posts),
        "original": len(own),
        "latest": dates[-1] if dates else np.nan,
        "gap": dates[-1] - dates[-2] if len(dates) > 1 else np.nan,
        "active": sum(dates[-1] - date <= 90 for date in dates),
        "comments": comments / count,
        "reactions": np.log1p(reactions).mean() if own else np.nan,
        "conversation": np.log1p(comments) - np.log1p(reactions.sum() / 10),
        "engaged": (reactions.sum() + comments) / ((followers + 1) * count),
    }


def read_profiles(root, pairs):
    rows, bios, histories = {}, {}, {}
    for person in pairs.loc[pairs.has_profile == 1, "person"].unique():
        profile = load_profile(person, root)
        path = root / "posts" / f"{person}.json"
        posts = json.loads(path.read_text(encoding="utf8"))["posts"]

        jobs = profile.get("fullPositions") or profile.get("position") or []
        role = jobs[0] if jobs else {}
        skills = profile.get("skills") or []
        bio = profile.get("summary") or ""
        headline = profile.get("headline") or ""
        followers = profile.get("followers") or 0
        staff = re.search(r"\d+", role.get("companyStaffCountRange") or "")

        titles = [str(job.get("title") or "") for job in jobs]
        names = [str(skill.get("name") or "") for skill in skills[:18]]
        histories[person] = tokens(headline), [tokens(title) for title in titles]
        bios[person] = " ".join([headline, *titles[:5], *names, bio])
        rows[person] = {
            "followers": np.log1p(followers),
            "jobs": len(jobs),
            "skills": len(skills),
            "premium": int(bool(profile.get("isPremium"))),
            "headline": len(headline),
            "bio": len(bio),
            "creator": int(bool(profile.get("isCreator"))),
            "staff": int(staff[0]) if staff else np.nan,
            "schools": len(profile.get("educations") or []),
            "languages": len(profile.get("languages") or []),
            "year": (role.get("start") or {}).get("year") or np.nan,
            "references": sum(skill.get("endorsementsCount") or 0 for skill in skills),
            **post_stats(posts, person, followers),
            "link_in_bio": int("URL⟩" in bio),
        }

    profiles = pd.DataFrame.from_dict(rows, orient="index")
    profiles = profiles.reindex(pairs.person).set_axis(pairs.index)
    return profiles, pairs.person.map(bios).fillna(""), role_match(pairs, histories)
