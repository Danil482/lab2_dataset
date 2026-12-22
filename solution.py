import json
from pathlib import Path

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
