"""Read the release from disk.

The archive unpacks into one folder, `data/` by default:

    pairs.csv                  one row per (person, campaign): split, label, first contact,
                               the lead's own list fields
    sequences.jsonl            each pair's planned sequence: every step, written for the person
    campaigns/CAMPAIGN_n.json  each campaign's steps: channel, delay, templates
    people.csv                 one row per person
    authors/AUTHOR_n.json      the profile of a person with one
    posts/AUTHOR_n.json        their posts published before the first message
    media/                     media files, once each, and media/manifest.jsonl
    split.json                 the people of each part
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def release(data_dir: Path | str = DATA_DIR) -> Path:
    data_dir = Path(data_dir)
    if not (data_dir / "pairs.csv").is_file():
        raise SystemExit(f"No release in {data_dir}. Unpack the archive there first "
                         "(see README, Get the data).")
    return data_dir


def load_pairs(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """One row per pair. `label` is 1 when the person replied within 60 days."""
    return pd.read_csv(release(data_dir) / "pairs.csv", keep_default_na=False,
                       dtype={"lead_title": str, "lead_industry": str, "lead_country": str})


def load_people(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(release(data_dir) / "people.csv")


def load_sequences(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """One row per (pair, step) of each pair's planned sequence: step, channel, branch (sent
    only on a condition), delay_days, subject (e-mail only) and text. Every step is given,
    whether it was sent or not: the steps a person really got would give the label away."""
    path = release(data_dir) / "sequences.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            record = json.loads(line)
            rows.extend({"pair": record["pair"], **step} for step in record["steps"])
    return pd.DataFrame(rows)


def load_campaigns(data_dir: Path | str = DATA_DIR) -> dict[str, list[dict]]:
    """Campaign code -> its steps, in order."""
    out = {}
    for path in sorted((release(data_dir) / "campaigns").glob("CAMPAIGN_*.json")):
        plan = json.loads(path.read_text(encoding="utf-8"))
        out[plan["campaign"]] = plan["steps"]
    return out


def load_profile(author: str, data_dir: Path | str = DATA_DIR) -> dict:
    return json.loads((release(data_dir) / "authors" / f"{author}.json").read_text(encoding="utf-8"))


def load_posts(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """One row per post of every person with a profile, in file order.

    A feed holds the person's own posts and the posts they reposted. A plain repost arrives
    as the original post, with the original's author and counters. `own` marks the posts
    whose `author.code` is the feed's owner.
    """
    rows = []
    for path in sorted((release(data_dir) / "posts").glob("AUTHOR_*.json")):
        feed = json.loads(path.read_text(encoding="utf-8"))
        owner = feed["author"]
        for p in feed["posts"]:
            a = p.get("author")
            rows.append({
                "author": owner,
                "post": p["urn"],
                "own": isinstance(a, dict) and a.get("code") == owner,
                # `postedAt` is LinkedIn's relative display string; the time is
                # `postedDateTimestamp`, in ms since the epoch.
                "posted_at": p.get("postedDateTimestamp"),
                "content_type": p.get("contentType"),
                "reactions": p.get("totalReactionCount") or 0,
                "comments": p.get("commentsCount") or 0,
                "reposts": p.get("repostsCount") or 0,
                "text_len": len(p.get("text") or ""),
                "text": p.get("text") or "",
            })
    return pd.DataFrame(rows)
