"""Data for the current contact and the recipient's own posts."""

import csv
import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from kairos_outreach.features import MANAGER, SENIOR

TAG = re.compile(r"⟨[^⟩]*⟩|<[^>]*>|\b(?:AUTHOR|PERSON|ORG|COMPANY|URL)_\d+\b", re.I)
WORDS = re.compile(r"[^\W\d_]{3,}", re.UNICODE)
ROLES = {
    "founder": r"founder|owner|entrepreneur",
    "executive": r"\b(?:c[oetmfri]o|chief|president|partner|vp)\b",
    "commercial": r"sales|business development|commercial|revenue|account executive",
    "marketing": r"marketing|brand|growth|advertising|communications",
    "people": r"talent|recruit|human resources|\bhr\b",
    "technical": r"engineer|developer|technology|software|data|product",
    "advisory": r"consult|advisor|coach|mentor|freelanc",
}


def clean(value) -> str:
    return " ".join(TAG.sub(" ", str(value or "")).lower().split())


def tokens(text: str) -> set[str]:
    return set(WORDS.findall(text)) - ENGLISH_STOP_WORDS


@dataclass
class Inputs:
    keys: pd.DataFrame
    numeric: pd.DataFrame
    categories: pd.DataFrame
    text: pd.DataFrame


def rows_for(root):
    """Read the fields of the current pair only. Expose training labels only."""
    fields = (
        "pair",
        "person",
        "campaign",
        "split",
        "first_channel",
        "first_step",
        "lead_country",
        "lead_industry",
        "lead_title",
        "lead_email",
    )
    rows = []
    with (root / "pairs.csv").open(newline="", encoding="utf-8-sig") as file:
        for record in csv.DictReader(file):
            row = {field: record[field] for field in fields}
            row["label"] = int(record["label"]) if row["split"] == "train" else -1
            rows.append(row)
    result = pd.DataFrame(rows)
    if (
        result.pair.duplicated().any()
        or result.duplicated(["person", "campaign"]).any()
        or (result.groupby("person").split.nunique() != 1).any()
    ):
        raise ValueError("Invalid pair or person split")
    official = json.loads((root / "split.json").read_text(encoding="utf-8"))["parts"]
    parts = ("train", "val", "test")
    if set(result.split) != set(parts):
        raise ValueError("Expected the three official splits")
    for part in parts:
        if set(result.loc[result.split == part, "person"]) != set(official[part]):
            raise ValueError(f"{part} disagrees with official split")
    # Keep file order within the two separate MiniLM batches.
    return pd.concat(
        [result[result.split != "test"], result[result.split == "test"]], ignore_index=True
    )


def summarize(own):
    """Use authored content and publication intervals only. Silence and no feed coincide."""
    own = sorted(own, key=lambda p: p.get("postedDateTimestamp") or 0, reverse=True)
    raw = [str(p.get("text") or "") for p in own]
    recent = " ".join(clean(x)[:550] for x in raw[:8])
    times = (
        np.array(
            [p["postedDateTimestamp"] for p in own if p.get("postedDateTimestamp")], dtype=float
        )
        / 86_400_000
    )
    span = float(times[0] - times[-1]) if len(times) else 0.0
    n = len(own)
    stats = dict(
        present=float(n > 0),
        volume=np.log1p(n),
        log_span=np.log1p(span / 30),
        frequency=np.log1p(n / max(1.0, span / 30)),
        recent=0.0,
        gap=np.log1p(np.median(-np.diff(times))) if len(times) > 1 else 0.0,
    )
    if len(times):
        stats["recent"] = np.log1p(np.sum(times >= times[0] - 30))
    for fmt in ("article", "document", "image", "linkedInVideo", "poll"):
        stats[fmt] = sum(p.get("contentType") == fmt for p in own) / max(n, 1)
    annotations = {
        "question": r"\?",
        "hashtags": r"#\w",
        "link": r"⟨URL⟩|https?://",
        "mentions": r"⟨(?:ORG|AUTHOR|PERSON)_\d+⟩|⟨HANDLE⟩",
        "outreach": r"\b(?:message me|dm me|contact|connect|let.s talk|reach out)\b",
        "event": r"\b(?:event|webinar|conference|visit|booth|register|join us)\b",
        "announce": r"\b(?:proud|thrilled|excited|delighted|announce|honored)\b",
        "thanks": r"\b(?:thanks?|thank you|grateful|appreciate)\b",
        "hiring": r"\b(?:hiring|job|vacancy|recruit|apply now)\b",
    }
    for key, pattern in annotations.items():
        matcher = re.compile(pattern, re.I)
        stats[key] = sum(bool(matcher.search(x)) for x in raw) / max(1, n)
    stats["length"] = np.log1p(sum(map(len, raw)) / max(1, n)) / 3
    stats["lines"] = np.log1p(sum(x.count("\n") for x in raw) / max(1, n))
    stats["vocab"] = np.log1p(len(tokens(recent))) / 2
    return stats, recent


def posts_for(root, person):
    path = root / "posts" / (person + ".json")
    if not path.is_file():
        return summarize([])
    feed = json.loads(path.read_text(encoding="utf-8"))
    if feed["author"] != person:
        raise ValueError("Feed owner mismatch")
    own = [
        p
        for p in feed["posts"]
        if isinstance(p.get("author"), dict) and p["author"].get("code") == person
    ]
    return summarize(own)


def message_features(raw):
    text = clean(raw)
    return (
        dict(
            plan_size=np.log1p(len(text)) / 3,
            org=np.log1p(raw.count("⟨RECIPIENT_ORG⟩")),
            quote=np.log1p(raw.count("⟨QUOTE⟩")),
            placeholders=np.log1p(raw.count("⟨RECIPIENT_TITLE⟩") + raw.count("⟨LOCATION⟩")),
            plan_questions=np.log1p(raw.count("?")),
        ),
        text,
        tokens(text),
    )


def make_inputs(root):
    rows = rows_for(root)
    keep = set(rows.pair)
    print("Reading planned messages", flush=True)
    messages, unique = {}, {}
    with (root / "sequences.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["pair"] not in keep:
                continue
            raw = " ".join(
                str(s.get(k) or "") for s in record["steps"] for k in ("subject", "text")
            )
            if raw not in unique:
                unique[raw] = message_features(raw)
            messages[record["pair"]] = unique[raw]
    if set(messages) != keep:
        raise ValueError("Planned messages missing")
    print("Reading pre-contact originals", flush=True)
    feeds = {person: posts_for(root, person) for person in rows.person.unique()}
    post_tokens = {person: tokens(s) for person, (_, s) in feeds.items()}
    numeric, categories, documents = [], [], []

    def similarity(a, b):
        return len(a & b) / np.sqrt(len(a) * len(b)) if a and b else 0.0

    for r in rows.itertuples(index=False):
        hist, post = feeds[r.person]
        plan, msg, terms = messages[r.pair]
        title, industry, country = map(clean, [r.lead_title, r.lead_industry, r.lead_country])
        role = (title + " " + industry).strip()
        lead_terms = tokens(role)
        authored = post_tokens[r.person]
        flags = [int(bool(str(s).strip())) for s in (r.lead_title, r.lead_industry, r.lead_country)]
        pattern = str(flags[0] + 2 * flags[1] + 4 * flags[2])
        channel = r.first_channel
        path = channel + "/" + pattern
        f = dict(
            has_title=flags[0],
            has_industry=flags[1],
            has_country=flags[2],
            invite=int(channel == "linkedin_invite"),
            direct=int(channel == "linkedin_message"),
            first=np.log1p(int(r.first_step)),
            work=int(r.lead_email == "corporate"),
            free=int(r.lead_email == "free"),
            senior=int(bool(SENIOR.search(title))),
            manager=int(bool(MANAGER.search(title))),
            title_len=np.log1p(len(title)) / 2,
            role_match=similarity(terms, lead_terms),
            post_match=similarity(terms, authored),
            alignment=similarity(lead_terms, authored),
        )
        for key, regex in ROLES.items():
            f[key] = int(bool(re.search(regex, title)))
        numeric.append(dict(**f, **hist, **plan))
        categories.append(
            dict(
                pattern=pattern,
                path=path,
                channel=channel,
                mail=r.lead_email,
                step=str(r.first_step),
                country=country,
                industry=industry,
                campaign=r.campaign,
            )
        )
        documents.append((role, post, msg))
    return Inputs(
        rows[["pair", "person", "campaign", "split", "label"]].copy(),
        pd.DataFrame(numeric, dtype=float),
        pd.DataFrame(categories),
        pd.DataFrame(documents, columns=["role", "posts", "message"]),
    )
