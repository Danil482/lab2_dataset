"""Build label-free text inputs from the outreach release."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from kairos_outreach.data import load_campaigns, load_profile


@dataclass
class Corpus:
    documents: pd.DataFrame
    people: pd.Series
    post_owners: dict[str, set[str]]


def _clean(value) -> str:
    if not isinstance(value, str):
        return ""
    # Preserve the type of the placeholder but discard persistent entity codes.
    value = re.sub(r"\b([A-Z][A-Z_]+)_\d+\b", r"\1", value)
    return " ".join(value.split())


def _job_text(items, fields):
    if isinstance(items, (str, dict)):
        items = [items]
    for item in items or []:
        if isinstance(item, dict):
            yield from (_clean(item.get(k)) for k in fields)
        else:
            yield _clean(item)


def _profile(record: dict) -> str:
    jobs = record.get("fullPositions") or record.get("position")
    parts = [
        _clean(record.get("headline")),
        _clean(record.get("summary")),
        *_job_text(jobs, ("title", "jobTitle", "description", "companyIndustry", "industry")),
        *_job_text(record.get("skills"), ("name", "skill")),
    ]
    return "\n".join(dict.fromkeys(filter(None, parts)))


def _sequence(steps: list[dict]) -> str:
    lines = []
    for step in steps:
        nested = step.get("template")
        fields = nested if isinstance(nested, dict) else step
        subject = _clean(fields.get("subject") or fields.get("subject_template"))
        text = _clean(
            fields.get("text")
            or fields.get("body_template")
            or fields.get("text_template")
            or nested
        )
        if subject or text:
            lines.append(" ".join(filter(None, (subject, text))))
    return "\n".join(lines)


def read_corpus(data_dir: Path | str) -> Corpus:
    """Keep author and post keys for joins only. One line per post or message step."""
    data = Path(data_dir)
    pairs = pd.read_csv(
        data / "pairs.csv",
        dtype=str,
        keep_default_na=False,
        usecols=["pair", "person", "campaign", "lead_title"],
    )
    pairs = pairs.set_index("pair", verify_integrity=True)
    mask = pd.read_csv(data / "people.csv", usecols=["person", "has_profile"])
    available = set(mask.loc[mask.has_profile == 1, "person"])
    profiles, originals, reposts = {}, {}, {}
    owners = defaultdict(set)
    for person in pairs.person.unique():
        if person not in available:
            continue
        profiles[person] = _profile(load_profile(person, data))
        feed = json.loads((data / "posts" / f"{person}.json").read_text(encoding="utf-8"))
        if feed["author"] != person:
            raise ValueError("Mismatched feed owner")
        own, shared = [], []
        for post in sorted(
            feed["posts"], key=lambda p: p.get("postedDateTimestamp") or 0, reverse=True
        ):
            owners[str(post["urn"])].add(person)
            author = post.get("author")
            is_own = isinstance(author, dict) and author.get("code") == person
            text = _clean(post.get("text"))
            if text:
                (own if is_own else shared).append(text)
        originals[person] = "\n".join(own)
        reposts[person] = "\n".join(shared)

    messages = {}
    with (data / "sequences.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                if record["pair"] in messages:
                    raise ValueError("Duplicate sequence")
                messages[record["pair"]] = _sequence(record["steps"])
    plans = {code: _sequence(steps) for code, steps in load_campaigns(data).items()}
    if set(messages) != set(pairs.index) or not set(pairs.campaign).issubset(plans):
        raise ValueError("Incomplete planned sequences or templates")
    documents = pd.DataFrame(
        {
            "title": pairs.lead_title.map(_clean),
            "profile": pairs.person.map(profiles).fillna(""),
            "own": pairs.person.map(originals).fillna(""),
            "repost": pairs.person.map(reposts).fillna(""),
            "message": pairs.index.map(messages),
            "template": pairs.campaign.map(plans),
        },
        index=pairs.index,
    )
    return Corpus(documents, pairs.person, dict(owners))


def build_documents(data_dir: Path | str) -> pd.DataFrame:
    """Return title, profile, own, repost, message and template text indexed by pair."""
    return read_corpus(data_dir).documents
