"""Contact, profile, post and planned message features for each pair."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from kairos_outreach import features as baseline
from kairos_outreach.data import DATA_DIR, load_campaigns, load_pairs, load_profile

# Keep pseudonym numbers out of word overlap, including in repeated templates.
TAG = re.compile(r"⟨[^⟩]*⟩|\b[A-Z]+_\d+\b")
WORD = re.compile(r"[^\W\d_]{2,}")
ROLES = {
    "recruiting": r"recruit\w*|hr|talent|people|human resources",
    "marketing": r"marketing|content|brand|communications?|growth|cmo|seo",
    "sales": r"sales|account|partnerships?|commercial|business development|revenue",
    "engineering": r"engineer\w*|developer|software|tech\w*|cto|it|architect",
    "data": r"data|analytics?|ai|ml|science",
    "product": r"product|design\w*|ux",
    "finance": r"financ\w*|accounting|investment|cfo",
    "operations": r"operations?|coo|logistics|supply chain",
}
LEVELS = {
    "owner": r"(?:co[- ]?)?founder|owner|partner",
    "executive": r"chief|ceo|cto|coo|cfo|cmo|cio|president|vp|vice president",
    "director": r"director|head|principal",
    "manager": r"manager|lead|supervisor",
    "senior": r"senior|sr|staff",
    "junior": r"intern|student|junior|jr|trainee",
}


def _category(text: str, patterns: dict) -> str:
    if not text:
        return "missing"
    for name, pattern in patterns.items():
        if re.search(rf"\b(?:{pattern})\b", text):
            return name
    return "other"


def _clean(text: str) -> str:
    return " ".join(TAG.sub(" ", text or "").casefold().split())


def _words(text: str) -> list[str]:
    return WORD.findall(_clean(text))


def _coverage(terms: set, vocabulary: set | None) -> float:
    return len(terms & vocabulary) / len(terms) if terms and vocabulary else np.nan


def _lead(row) -> dict:
    title = _clean(row.lead_title)
    return {
        "lead_role": _category(title, ROLES),
        "lead_level": _category(title, LEVELS),
        "lead_title_words": len(title.split()),
    }


def _month(position: dict, key: str) -> int | None:
    value = position.get(key) or position.get(key + "Date") or {}
    if not isinstance(value, dict):
        return None
    try:
        year = int(value["year"])
        month = int(value.get("month") or 1)
    except (KeyError, ValueError, TypeError):
        return None
    if 1900 <= year <= 2026 and 1 <= month <= 12:
        return year * 12 + month - 1
    return None


def _profile(profile: dict) -> tuple[dict, set]:
    positions = profile.get("fullPositions") or profile.get("position") or []
    if isinstance(positions, dict):
        positions = [positions]
    starts, tenures, titles = [], [], []
    for pos in positions:
        if not isinstance(pos, dict):
            continue
        titles.append(pos.get("title") or pos.get("jobTitle") or "")
        start, end = _month(pos, "start"), _month(pos, "end")
        if start is not None:
            starts.append(start)
            if end is not None and end >= start:
                tenures.append(end - start)
    # Intervals between distinct position starts can include overlapping roles.
    intervals = np.diff(sorted(set(starts)))
    headline, summary = profile.get("headline") or "", profile.get("summary") or ""
    followers = profile.get("followers")
    primary = positions[0] if positions and isinstance(positions[0], dict) else {}
    staff = re.search(r"[0-9][0-9,]*", primary.get("companyStaffCountRange") or "")
    cols = {
        "profile_followers_missing": int(followers is None),
        "profile_company_staff_log": np.log1p(int(staff[0].replace(",", ""))) if staff else np.nan,
        "profile_current_positions": sum(
            bool(p.get("start")) and not (p.get("end") or {}).get("year")
            for p in positions
            if isinstance(p, dict) and isinstance(p.get("end") or {}, dict)
        ),
        "profile_endorsed_skills": sum(
            bool(s.get("endorsementsCount"))
            for s in profile.get("skills") or []
            if isinstance(s, dict)
        ),
        "profile_positions_span_months": np.sum(intervals) if intervals.size else np.nan,
        "profile_completed_tenure_months": np.median(tenures) if tenures else np.nan,
    }
    return cols, set(_words(" ".join([headline, summary, *titles])))


def _posts(feed: list, owner: str) -> dict:
    own = [
        p for p in feed if isinstance(p.get("author"), dict) and p["author"].get("code") == owner
    ]
    dates = np.array([p.get("postedDateTimestamp") for p in own], dtype=float)
    dates = np.sort(dates[np.isfinite(dates) & (dates > 0)]) / 86_400_000
    comments = np.array([p.get("commentsCount") or 0 for p in own], dtype=float)
    reactions = np.array([p.get("totalReactionCount") or 0 for p in own], dtype=float)
    interactions = (
        comments + reactions + np.array([p.get("repostsCount") or 0 for p in own], dtype=float)
    )

    return {
        "post_feed_size": len(feed),
        "post_reshare_share": 1 - len(own) / len(feed) if feed else np.nan,
        "post_has_own": int(bool(own)),
        "post_active_days": len(np.unique(np.floor(dates))) if dates.size else np.nan,
        "post_zero_interaction_share": (interactions == 0).mean() if own else np.nan,
        "post_comments_to_reactions": comments.sum() / (1 + reactions.sum()) if own else np.nan,
    }


def _message(step: dict) -> str:
    return " ".join([step.get("subject") or "", step.get("text") or ""])


def _template(step: dict) -> Counter | None:
    text = (
        step.get("text")
        or step.get("body_template")
        or step.get("text_template")
        or step.get("template")
    )
    subject = step.get("subject") or step.get("subject_template") or ""
    if isinstance(text, dict):
        subject = text.get("subject") or subject
        text = text.get("text")
    if not isinstance(text, str) or not text:
        return None
    return Counter(_words(f"{subject} {text}"))


def _step_id(step) -> str:
    return str(step).removesuffix(".0")


def _index_plan(steps: list) -> dict:
    by_step = defaultdict(list)
    for step in steps:
        key = _step_id(step["step"])
        by_step[key].append((step.get("channel"), step.get("branch"), _template(step)))
    return dict(by_step)


def _match(step: dict, candidates: list) -> Counter | None:
    if len(candidates) == 1:
        return candidates[0][2]
    # Some plans can branch within a single step. Leave ambiguous matches missing.
    matches = [
        ref
        for channel, branch, ref in candidates
        if channel == step.get("channel") and branch == step.get("branch")
    ]
    return matches[0] if len(matches) == 1 else None


def _messages(row, steps: list, templates: dict, profile_words: set | None) -> dict:
    """Compare the planned first contact to its template, matching channel and branch."""
    first = _step_id(row.first_step)
    first_count, first_change = np.nan, np.nan
    terms = set()
    for step in steps:
        key = _step_id(step["step"])
        words = _words(_message(step))
        terms.update(words)
        if np.isnan(first_count) and key == first and step.get("channel") == row.first_channel:
            first_count = len(words)
            reference = _match(step, templates.get(key, []))
            if reference is not None:
                added = Counter(words) - reference
                first_change = sum(added.values()) / max(1, first_count)
    title = set(_words(row.lead_title))
    return {
        "msg_first_words": first_count,
        "msg_first_added_share": first_change,
        "msg_title_coverage": _coverage(title, terms),
        "profile_title_coverage": _coverage(title, profile_words),
    }


def build(data_dir=DATA_DIR) -> pd.DataFrame:
    """Return one row per pair, preserving the original order and baseline values."""
    root = Path(data_dir)
    pairs = load_pairs(root)
    base = baseline.build(root).set_index("pair", verify_integrity=True)
    base = base.drop(columns=["label", "split", "campaign", "person"]).add_prefix("base_")
    plans = {code: _index_plan(steps) for code, steps in load_campaigns(root).items()}
    sequences = {}
    with (root / "sequences.jsonl").open(encoding="utf-8") as records:
        for line in records:
            if line.strip():
                record = json.loads(line)
                if record["pair"] in sequences:
                    raise ValueError("Duplicate planned sequence")
                sequences[record["pair"]] = record["steps"]
    if sequences.keys() != set(base.index):
        raise ValueError("Sequences do not match pair IDs")

    rows = {}
    for owner, group in pairs.groupby("person", sort=False):
        person, profile_words = {}, None
        if base.at[group["pair"].iat[0], "base_has_profile"]:
            feed = json.loads((root / "posts" / f"{owner}.json").read_text(encoding="utf-8"))
            if feed["author"] != owner:
                raise ValueError("Feed owner does not match file")
            person = _posts(feed["posts"], owner)
            profile, profile_words = _profile(load_profile(owner, root))
            person.update(profile)
        for row in group.itertuples(index=False):
            messages = _messages(row, sequences.pop(row.pair), plans[row.campaign], profile_words)
            rows[row.pair] = {**_lead(row), **person, **messages}
    extra = pd.DataFrame.from_dict(rows, orient="index").reindex(base.index)
    return pd.concat([base, extra], axis=1)
