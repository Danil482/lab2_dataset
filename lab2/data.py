"""Read the supplied release once and cache predictors without using reply labels."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from kairos_outreach import features as original
from kairos_outreach.data import load_pairs, load_people

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "lab2"
DEFAULT_DATA = "/Volumes/DEXP W500C/social media course/lab_2/data"
KEYS = ["pair", "person", "campaign", "split", "label"]
TEXT = ["profile_text", "post_text", "message_text"]
TAGS = re.compile(r"⟨[^⟩]*⟩")
WORDS = re.compile(r"[a-zA-Z]{3,}")
CATEGORIES = ["lead_title", "lead_industry", "lead_country", "profile_industry",
              "profile_country", "primary_language", "company_size", "employment_type"]


def clean(value):
    return re.sub(r"\s+", " ", TAGS.sub(" ", str(value or ""))).strip()


def entries(value):
    return [v for v in (value or []) if isinstance(v, dict)] if isinstance(value, list) else []


def words(value):
    return set(WORDS.findall(clean(value).lower()))


def overlap(a, b):
    x, y = words(a), words(b)
    return len(x & y) / max(1, len(x | y))


def profile_features(profile):
    positions = entries(profile.get("fullPositions") or profile.get("position"))
    first = positions[0] if positions else {}
    geo = profile.get("geo") or {}
    locale = profile.get("primaryLocale") or {}
    if not isinstance(geo, dict): geo = {}
    if not isinstance(locale, dict): locale = {}
    text = [profile.get("headline"), profile.get("summary")]
    for pos in positions[:4]:
        text.extend(pos.get(k) for k in ("title", "companyIndustry", "description"))
    for field, names in (("skills", ["name"]), ("languages", ["name"]),
                         ("educations", ["degree", "fieldOfStudy", "description"])):
        for item in entries(profile.get(field)):
            text.extend(item.get(k) for k in names)
    description = " ".join(clean(t) for t in text if t)[:12000]
    return {
        "profile_text": description,
        "profile_industry": clean(first.get("companyIndustry"))[:150],
        "profile_country": clean(geo.get("country") or geo.get("countryName"))[:100],
        "primary_language": clean(locale.get("language"))[:30],
        "company_size": clean(first.get("companyStaffCountRange"))[:50],
        "employment_type": clean(first.get("employmentType"))[:60],
        "position_description_len": sum(len(clean(p.get("description"))) for p in positions),
        "n_current_positions": sum(not bool(p.get("end")) for p in positions),
        "n_honors": len(profile.get("honors") or []),
        "n_publications": len(profile.get("publications") or []),
        "n_supported_locales": len(profile.get("supportedLocales") or []),
        "profile_word_count": len(description.split()),
    }


def post_features(posts, owner):
    # Only the release's pre-contact feed. No data from Lab 1 is read.
    own = [p for p in posts if isinstance(p.get("author"), dict)
           and p["author"].get("code") == owner]
    own.sort(key=lambda p: p.get("postedDateTimestamp") or 0, reverse=True)
    texts = [clean(p.get("text")) for p in own]
    reactions = np.array([p.get("totalReactionCount") or 0 for p in own], float)
    comments = np.array([p.get("commentsCount") or 0 for p in own], float)
    lengths = np.array([len(t) for t in texts], float)
    return {
        "post_text": " ".join(texts[:5])[:12000],
        "own_share": len(own) / max(1, len(posts)),
        "reactions_log_median": float(np.median(np.log1p(reactions))) if len(own) else np.nan,
        "reactions_log_std": float(np.std(np.log1p(reactions))) if len(own) else np.nan,
        "recent_reactions_log": float(np.mean(np.log1p(reactions[:5]))) if len(own) else np.nan,
        "zero_reaction_share": float(np.mean(reactions == 0)) if len(own) else np.nan,
        "comments_log_mean": float(np.mean(np.log1p(comments))) if len(own) else np.nan,
        "text_len_std": float(lengths.std()) if len(own) else np.nan,
        "post_question_share": sum("?" in t for t in texts) / max(1, len(own)),
        "post_link_share": sum("⟨URL⟩" in (p.get("text") or "") for p in own) / max(1, len(own)),
        "has_own_posts": int(bool(own)),
    }


def sequence_features(steps):
    text = " ".join(clean(s.get("subject")) + " " + clean(s.get("text")) for s in steps)
    raw = " ".join(str(s.get("text") or "") for s in steps)
    return {
        "message_text": text[:12000],
        "planned_steps": len(steps),
        "planned_email_steps": sum(s.get("channel") == "email" for s in steps),
        "planned_branch_share": sum(bool(s.get("branch")) for s in steps) / max(1, len(steps)),
        "planned_delay_days": sum(s.get("delay_days") or 0 for s in steps),
        "message_len": len(text),
        "message_question_count": text.count("?"),
        "message_quote_count": raw.count("⟨QUOTE⟩"),
        "message_title_count": raw.count("⟨RECIPIENT_TITLE⟩"),
        "message_org_count": raw.count("⟨RECIPIENT_ORG⟩"),
    }


def signature(root):
    h = hashlib.sha256(Path(__file__).read_bytes())
    for name in ("pairs.csv", "people.csv", "split.json", "sequences.jsonl"):
        h.update((root / name).read_bytes())
    for folder in ("authors", "posts"):
        for p in sorted((root / folder).glob("AUTHOR_*.json")):
            st = p.stat()
            h.update(f"{folder}/{p.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def validate_split(frame, root):
    split = json.loads((root / "split.json").read_text())["parts"]
    assert not frame.pair.duplicated().any()
    assert frame.groupby("person").split.nunique().max() == 1
    for part in ("train", "val", "test"):
        assert set(frame.loc[frame.split == part, "person"]) == set(split[part])


def load_frame(data=DEFAULT_DATA):
    root = Path(data).resolve()
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    path = OUT / "cache" / "features.joblib"
    key = signature(root)
    if path.exists():
        cached = joblib.load(path)
        if cached["signature"] == key:
            return cached
        if (OUT / "selection.json").exists():
            raise RuntimeError("Data/features changed after selection; use a fresh results directory.")
    people = load_people(root)
    profiles, advanced, records = {}, {}, []
    authors = sorted(people.loc[people.has_profile == 1, "person"])
    for i, author in enumerate(authors):
        p = json.loads((root / "authors" / f"{author}.json").read_text())
        feed = json.loads((root / "posts" / f"{author}.json").read_text())
        profiles[author] = p
        advanced[author] = {**profile_features(p), **post_features(feed["posts"], author)}
        for post in feed["posts"]:
            a = post.get("author")
            records.append(dict(author=author, post=post["urn"],
                own=isinstance(a, dict) and a.get("code") == author,
                posted_at=post.get("postedDateTimestamp"), content_type=post.get("contentType"),
                reactions=post.get("totalReactionCount") or 0, comments=post.get("commentsCount") or 0,
                reposts=post.get("repostsCount") or 0, text_len=len(post.get("text") or "")))
        if (i + 1) % 500 == 0: print(f"Read {i+1}/{len(authors)} profiles and pre-contact feeds", flush=True)
    # Use the repository's exact baseline definitions, while reusing the files read above.
    saved_profile, saved_posts = original.load_profile, original.load_posts
    original.load_profile = lambda author, _: profiles[author]
    original.load_posts = lambda _: pd.DataFrame(records)
    try:
        frame = original.build(root)
    finally:
        original.load_profile, original.load_posts = saved_profile, saved_posts
    baseline_cols = [c for c in frame if c not in KEYS]
    extras = pd.DataFrame.from_dict(advanced, orient="index")
    frame = frame.join(extras, on="person")
    pairs = load_pairs(root)
    for c in ("lead_title", "lead_industry", "lead_country"):
        frame[c] = pairs[c].map(clean).str.lower().str.slice(0, 200)
    seqs = {}
    with (root / "sequences.jsonl").open() as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line); seqs[r["pair"]] = sequence_features(r["steps"])
    frame = frame.join(pd.DataFrame.from_dict(seqs, orient="index"), on="pair")
    for c in TEXT + CATEGORIES: frame[c] = frame[c].fillna("")
    frame["profile_text"] = (frame.lead_title + " " + frame.lead_industry + " " + frame.profile_text).str.strip()
    frame["profile_message_overlap"] = [overlap(a, b) for a, b in zip(frame.profile_text, frame.message_text)]
    frame["posts_message_overlap"] = [overlap(a, b) for a, b in zip(frame.post_text, frame.message_text)]
    frame["text_len_per_follower"] = frame.text_len_mean / (1 + frame.followers_log)
    frame["engagement_per_follower"] = frame.reactions_log_mean - frame.followers_log
    numeric = [c for c in frame if c not in KEYS + TEXT + CATEGORIES]
    frame[numeric] = frame[numeric].astype(float).replace([np.inf, -np.inf], np.nan)
    validate_split(frame, root)
    cached = dict(frame=frame, baseline_columns=baseline_cols, numeric_columns=numeric,
                  categorical_columns=CATEGORIES, signature=key, source=str(root), posts=len(records))
    joblib.dump(cached, path, compress=3)
    print(f"Cached {len(frame)} pairs, {len(baseline_cols)} baseline / {len(numeric)} numeric predictors", flush=True)
    return cached


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--data", default=DEFAULT_DATA)
    load_frame(p.parse_args().data)
