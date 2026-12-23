import json
from pathlib import Path

import numpy as np
import pandas as pd

DAY_MS = 86_400_000


def calendar_features(base, root):
    rows = {}
    for author in base.loc[base.has_profile.eq(1), "person"].unique():
        path = Path(root) / "posts" / f"{author}.json"
        feed = json.loads(path.read_text(encoding="utf-8"))
        times = [p["postedDateTimestamp"] for p in feed["posts"] if p.get("postedDateTimestamp")]
        own = [
            p["postedDateTimestamp"]
            for p in feed["posts"]
            if p.get("postedDateTimestamp")
            and isinstance(p.get("author"), dict)
            and p["author"].get("code") == author
        ]
        if times:
            last = max(times)
            rows[author] = dict(
                last_feed_month=last // (30 * DAY_MS),
                last_own_month=max(own) // (30 * DAY_MS) if own else np.nan,
                original_lag=(last - max(own)) / DAY_MS if own else np.nan,
                feed_quarter=sum(last - t < 90 * DAY_MS for t in times),
            )
    return (
        base[["person"]]
        .join(pd.DataFrame.from_dict(rows, orient="index"), on="person")
        .drop(columns="person")
    )
