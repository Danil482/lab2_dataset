import json
from pathlib import Path

import numpy as np
import pandas as pd

from kairos_outreach.data import load_people, load_profile


def own_posts(person: str, data_dir: Path) -> str:
    feed = json.loads((data_dir / "posts" / f"{person}.json").read_text(encoding="utf-8"))
    posts = [
        post for post in feed["posts"]
        if isinstance(post.get("author"), dict)
        and post["author"].get("code") == person
        and post.get("text")
    ]
    posts.sort(key=lambda post: int(post.get("postedDateTimestamp") or 0), reverse=True)
    return "\n\n".join(post["text"][:1500] for post in posts[:8])


def recipient_documents(pairs: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    people = load_people(data_dir)
    profiles = {}
    posts = {}
    for person in people.loc[people["has_profile"] == 1, "person"]:
        profile = load_profile(person, data_dir)
        profiles[person] = "\n".join((profile.get("headline") or "", profile.get("summary") or ""))
        posts[person] = own_posts(person, data_dir)
    return pd.DataFrame(
        {
            "lead": pairs["lead_title"].str.cat(pairs["lead_industry"], sep="\n", na_rep=""),
            "profile": pairs["person"].map(profiles).fillna(""),
            "posts": pairs["person"].map(posts).fillna(""),
        },
        index=pairs.index,
    )


def rank_relative(values, sample, query):
    out = np.full((len(query), values.shape[1]), np.nan)
    for col in range(values.shape[1]):
        observed = values[sample, col]
        subset = observed[np.isfinite(observed)]
        if len(subset) < 5:
            continue
        ordered = np.sort(subset)
        request = values[query, col]
        lower = np.searchsorted(ordered, request, side="left")
        upper = np.searchsorted(ordered, request, side="right")
        out[:, col] = (lower + upper - len(ordered)) / (len(ordered) + 10)
        out[~np.isfinite(request), col] = np.nan
    return out


def card(rows, base):
    current = base.copy()
    available = current["has_profile"].eq(1)
    for name in ("n_own_posts", "n_posts_with_reposts", "posts_per_30_days"):
        current.loc[available, name] = current.loc[available, name].fillna(0)
    current["has_feed"] = current["n_posts_with_reposts"].gt(0).astype(float)
    current["has_own"] = current["n_own_posts"].gt(0).astype(float)
    current["comment_surplus"] = np.log1p(current["comments_mean"]) - current["reactions_log_mean"]
    current["activity_density"] = np.log1p(current["n_own_posts"]) - current["followers_log"]
    return current
