import json
import re

import numpy as np
import pandas as pd

from kairos_outreach.data import load_profile

KEYS = ["pair", "person", "campaign", "split", "label"]
TAG = re.compile(r"⟨[^⟩]*⟩|\b(?:AUTHOR|PERSON|ORG|PAIR|CAMPAIGN)_\d+\b", re.I)


def clean(text):
    return " ".join(TAG.sub(" ", str(text or "")).lower().split())


def histories(root, authors):
    rows = {}
    for author in authors:
        profile = load_profile(author, root)
        bio = clean((profile.get("headline") or "") + " " + (profile.get("summary") or ""))
        roles = profile.get("position") or profile.get("fullPositions") or []
        job = " ".join(
            clean(p.get("title")) + " " + clean(p.get("companyIndustry"))
            for p in roles[:3]
            if isinstance(p, dict)
        )
        skills = " ".join(
            clean(s.get("name")) for s in (profile.get("skills") or []) if isinstance(s, dict)
        )
        feed = json.loads((root / "posts" / f"{author}.json").read_text(encoding="utf-8"))
        own = [
            p
            for p in feed["posts"]
            if isinstance(p.get("author"), dict) and p["author"].get("code") == author
        ]
        own.sort(key=lambda p: p.get("postedDateTimestamp") or 0, reverse=True)
        words = [clean(p.get("text")) for p in own[:10]]
        row = dict(
            bio=bio,
            expertise=job + " " + skills,
            posts=" ".join(words)[:8000],
            missing_audience=int(profile.get("followers") is None),
            supported_locales=len(profile.get("supportedLocales") or []),
            own_share=len(own) / max(1, len(feed["posts"])),
            bio_words=len(bio.split()),
            bio_question=bio.count("?"),
        )
        if own:
            row.update(
                questions=np.mean(["?" in t for t in words]),
                hashtags=np.mean([t.count("#") for t in words]),
                commented=np.mean([bool(p.get("commentsCount")) for p in own]),
                reactions_median=np.median([p.get("totalReactionCount") or 0 for p in own]),
            )
        rows[author] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def plans(root):
    records = {}
    with (root / "sequences.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            raw = " ".join(
                (s.get("subject") or "") + " " + (s.get("text") or "") for s in doc["steps"]
            )
            if doc["pair"] in records:
                raise ValueError("Duplicate plan")
            records[doc["pair"]] = dict(
                plan=clean(raw),
                plan_length=len(raw),
                quote_count=raw.count("⟨QUOTE⟩"),
                org_mentions=raw.count("⟨RECIPIENT_ORG⟩"),
            )
    return pd.DataFrame.from_dict(records, orient="index")
