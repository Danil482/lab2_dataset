"""Text and structured features from the tables-only Kairos Outreach release."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from kairos_outreach.data import load_pairs, load_profile, load_sequences
from kairos_outreach.features import build


KEYS = ("pair", "person", "campaign", "split", "label")
CATEGORIES = ("lead_industry", "lead_country", "first_channel")
REQUIRED = ("pairs.csv", "people.csv", "split.json", "sequences.jsonl", "authors/", "posts/")
QUOTE = re.compile(r"⟨QUOTE⟩", re.IGNORECASE)
REDACTED = re.compile(
    r"⟨[^⟩\n]+⟩|<[^>\n]+>|https?://\S+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|"
    r"\b(?:AUTHOR|PAIR|CAMPAIGN)_\d+\b",
    re.IGNORECASE,
)
WORD = re.compile(r"[^\W\d_]{3,}")


@dataclass
class Features:
    keys: pd.DataFrame
    baseline: pd.DataFrame
    tabular: pd.DataFrame
    text_stats: pd.DataFrame
    word_matches: pd.DataFrame
    documents: pd.DataFrame


def clean(value: str) -> str:
    return " ".join(REDACTED.sub(" ", unicodedata.normalize("NFKC", value)).casefold().split())


def words(text: str) -> set[str]:
    return set(WORD.findall(text)) - ENGLISH_STOP_WORDS


def overlap(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return np.nan
    return len(left & right) / math.sqrt(len(left) * len(right))


def text_field(record: dict, key: str) -> str:
    value = record.get(key)
    return value if isinstance(value, str) else ""


def profile_text(profile: dict) -> str:
    chunks = [text_field(profile, "headline"), text_field(profile, "summary")]
    positions = profile.get("fullPositions") or profile.get("position") or []
    if isinstance(positions, list):
        for position in positions[:5]:
            if isinstance(position, dict):
                chunks.extend([text_field(position, "title"), text_field(position, "description")])
    skills = profile.get("skills") or []
    if isinstance(skills, list):
        for skill in skills[:30]:
            chunks.append(text_field(skill, "name") if isinstance(skill, dict) else str(skill))
    return clean(" \n".join(chunks))[:7000]


def post_timestamp(post: dict) -> float:
    value = post.get("postedDateTimestamp")
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else 0.0


def post_text(root: Path, person: str) -> tuple[str, float]:
    with (root / "posts" / f"{person}.json").open(encoding="utf-8") as handle:
        posts = json.load(handle)["posts"]
    own = [p for p in posts if isinstance(p.get("author"), dict) and p["author"].get("code") == person]
    recent = sorted(own, key=post_timestamp, reverse=True)[:16]
    texts = [clean(text_field(post, "text"))[:700] for post in recent]
    nonempty = [text for text in texts if text]
    question_share = np.mean(["?" in text for text in nonempty]) if nonempty else np.nan
    return " \n".join(nonempty), float(question_share)


def validate_split(pairs: pd.DataFrame, root: Path) -> None:
    with (root / "split.json").open(encoding="utf-8") as handle:
        people = json.load(handle)["parts"]
    if set(pairs["split"]) != {"train", "val", "test"}:
        raise SystemExit("Expected train, val and test in pairs.csv.")
    if pairs["pair"].duplicated().any() or pairs.duplicated(["person", "campaign"]).any():
        raise SystemExit("Each (person, campaign) must have one unique pair.")
    if not pairs["label"].isin([0, 1]).all():
        raise SystemExit("Expected binary reply labels.")
    if pairs.groupby("person")["split"].nunique().gt(1).any():
        raise SystemExit("A person occurs in multiple splits.")
    for split, part in pairs.groupby("split"):
        if set(people[split]) != set(part["person"]):
            raise SystemExit(f"pairs.csv and split.json disagree on {split} people.")


def build_features(root: Path) -> Features:
    missing = [name for name in REQUIRED if not (root / name).exists()]
    if missing:
        raise SystemExit(f"Missing in {root}: {', '.join(missing)}. See the tables-only setup in README.md.")

    pairs = load_pairs(root)
    validate_split(pairs, root)
    baseline_frame = build(root).set_index("pair").loc[pairs["pair"]].reset_index()
    baseline = baseline_frame.drop(columns=list(KEYS))
    tabular = pd.concat([baseline, pairs[list(CATEGORIES)].fillna("").astype(str)], axis=1)

    profiles = {}
    for person in pairs.loc[baseline["has_profile"].eq(1), "person"].unique():
        profile = profile_text(load_profile(person, root))
        posts, question_share = post_text(root, person)
        profiles[person] = (profile, posts, words(profile), words(posts), question_share)
    empty_profile = ("", "", set(), set(), np.nan)

    leads = [clean(" \n".join(fields)) for fields in pairs[
        ["lead_title", "lead_industry", "lead_country"]
    ].itertuples(index=False, name=None)]
    lead_terms = [words(lead) for lead in leads]
    train_terms = {}
    for row, terms in zip(pairs.itertuples(index=False), lead_terms):
        if row.split == "train":
            train_terms.setdefault(row.person, set()).update(terms)
    word_degree = Counter()
    for person, terms in train_terms.items():
        _, _, profile_terms, post_terms, _ = profiles.get(person, empty_profile)
        word_degree.update(terms | profile_terms | post_terms)
    word_weight = {word: 1 / math.log1p(degree) for word, degree in word_degree.items()}

    steps = load_sequences(root)
    if not len(steps) or set(steps["pair"]) != set(pairs["pair"]):
        raise SystemExit("sequences.jsonl must have a planned sequence for every pair.")
    message_fields = steps.reindex(columns=["subject", "text"], fill_value="").fillna("")
    steps["message"] = message_fields["subject"] + "\n" + message_fields["text"]
    plans = steps.groupby("pair", sort=False)["message"].agg("\n".join)

    documents = []
    text_stats = []
    word_matches = []
    for row, lead, lead_words in zip(pairs.itertuples(index=False), leads, lead_terms):
        profile, posts, profile_terms, post_terms, question_share = profiles.get(row.person, empty_profile)
        raw_plan = plans[row.pair]
        plan = clean(raw_plan)
        plan_terms = words(plan)
        documents.append({"lead": lead, "profile": profile, "posts": posts, "plan": plan})
        text_stats.append({
            "plan_log_chars": math.log1p(len(plan)),
            "plan_quote_tags": len(QUOTE.findall(raw_plan)),
            "plan_lead_overlap": overlap(plan_terms, lead_words),
            "plan_profile_overlap": overlap(plan_terms, profile_terms),
            "plan_posts_overlap": overlap(plan_terms, post_terms),
            "profile_posts_overlap": overlap(profile_terms, post_terms),
            "post_question_share": question_share,
            "post_unique_words_log": math.log1p(len(post_terms)) if posts else np.nan,
        })
        matches = {}
        for field, terms in (("lead", lead_words), ("profile", profile_terms), ("posts", post_terms)):
            common = plan_terms & terms
            available = bool(plan_terms and terms)
            matches[f"plan_{field}_common_words"] = len(common) if available else np.nan
            matches[f"plan_{field}_jaccard"] = len(common) / len(plan_terms | terms) if available else np.nan
            matches[f"plan_{field}_weighted_overlap"] = (
                math.fsum(word_weight.get(term, 0.0) for term in common) if available else np.nan
            )
        word_matches.append(matches)

    return Features(
        pairs[list(KEYS)], baseline, tabular, pd.DataFrame(text_stats),
        pd.DataFrame(word_matches), pd.DataFrame(documents),
    )
