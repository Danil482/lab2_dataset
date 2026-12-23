"""Additional activity signals from the pre-contact feeds in Kairos Outreach."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DAY_MS = 86_400_000
GAPS = ("feed_last_gap", "feed_median_gap", "feed_log_gap_std", "feed_short_gaps", "feed_long_gaps")
ENGAGEMENT = ("own_recent_reactions", "own_recent_comments", "own_recent_reposts")
COUNTERS = ("totalReactionCount", "commentsCount", "repostsCount")


def summarize(posts, owner):
    """A repost carries the original publication time. Its counters are not the recipient's."""
    days, own = [], []
    for post in posts:
        stamp = post.get("postedDateTimestamp") or 0
        if not np.isfinite(stamp) or stamp <= 0:
            continue
        days.append(stamp / DAY_MS)
        author = post.get("author")
        if isinstance(author, dict) and author.get("code") == owner:
            own.append((stamp, *(max(0, post.get(key) or 0) for key in COUNTERS)))

    row = {}
    if len(days) >= 2:
        gaps = np.diff(np.sort(days))
        row.update(
            zip(
                GAPS,
                (
                    np.log1p(gaps[-1]) / 3,
                    np.log1p(np.median(gaps)) / 3,
                    np.log1p(gaps).std(),
                    (gaps < 2).mean(),
                    (gaps > 30).mean(),
                ),
            )
        )
    if own:
        # Keep all ties for the third latest publication, independently of JSON order.
        values = np.asarray(own, dtype=float)
        cutoff = np.sort(values[:, 0])[-min(3, len(values))]
        counters = values[values[:, 0] >= cutoff, 1:]
        row.update(zip(ENGAGEMENT, np.log1p(counters).mean(axis=0) / 2))
    return row


def augment(data, frame):
    """Add per-recipient columns to an activity table, preserving its pair index."""
    data = Path(data)
    pairs = pd.read_csv(data / "pairs.csv", usecols=["pair", "person"]).set_index(
        "pair", verify_integrity=True
    )
    people = pairs.loc[frame.index, "person"]
    values = {}
    for person in people[frame.base_has_profile.eq(1)].unique():
        feed = json.loads((data / "posts" / f"{person}.json").read_text(encoding="utf-8"))
        if feed["author"] != person:
            raise ValueError("Mismatched feed owner")
        values[person] = summarize(feed["posts"], person)
    extra = pd.DataFrame.from_dict(values, orient="index", columns=[*GAPS, *ENGAGEMENT])
    return frame.join(extra.reindex(people).set_axis(frame.index), validate="1:1")
