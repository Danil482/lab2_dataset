"""Numeric outreach features. Release texts stay in memory on the Colab VM."""
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from kairos_outreach.data import load_campaigns, load_pairs, load_posts
from kairos_outreach.features import build


def sequence_columns(data, campaigns_by_pair):
    plans = load_campaigns(data)
    templates = {campaign: {str(step.get("step", i)): step for i, step in enumerate(steps)}
                 for campaign, steps in plans.items()}
    result = []
    with (data / "sequences.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            pair = record["pair"]
            steps = record["steps"]
            plan = templates[campaigns_by_pair[pair]]
            counts = Counter()
            lengths, overlaps = [], []
            for i, step in enumerate(steps):
                text = (step.get("subject") or "") + " " + (step.get("text") or "")
                lengths.append(len(text.strip()))
                for tag in ("QUOTE", "RECIPIENT", "RECIPIENT_ORG", "SENDER"):
                    counts[tag.lower()] += text.count(f"⟨{tag}⟩")
                counts["conditional"] += bool(step.get("branch"))
                for channel in ("email", "linkedin_invite", "linkedin_message"):
                    counts[channel] += step.get("channel") == channel
                template = plan.get(str(step.get("step", i)), {})
                source = template.get("text") or template.get("template")
                if isinstance(source, str) and source.strip():
                    expected = set(re.findall(r"\w+", source.lower()))
                    actual = set(re.findall(r"\w+", str(step.get("text") or "").lower()))
                    overlaps.append(len(expected & actual) / max(1, len(expected | actual)))
            result.append(dict(pair=pair, steps=len(steps), length=sum(lengths),
                               first_length=lengths[0] if lengths else 0,
                               template_overlap=np.mean(overlaps) if overlaps else np.nan, **counts))
    return pd.DataFrame(result).set_index("pair").add_prefix("msg_")


def activity_columns(data):
    posts = load_posts(data)
    if posts.empty:
        return pd.DataFrame()
    posts["posted_at"] = pd.to_numeric(posts["posted_at"], errors="coerce")
    groups = posts.groupby("author")
    out = groups["own"].mean().to_frame("own_share")
    # Send dates are withheld. Anchor windows to the newest observable post.
    age = (groups["posted_at"].transform("max") - posts["posted_at"]) / 86_400_000
    for limit in (30, 90, 365):
        out[f"posts_last_{limit}d_of_feed"] = (age <= limit).groupby(posts["author"]).sum()
    out["latest_post_epoch_days"] = groups["posted_at"].max() / 86_400_000
    return out.add_prefix("activity_")


def build_features(data_dir):
    data = Path(data_dir)
    pairs = load_pairs(data).set_index("pair", verify_integrity=True)
    base = build(data).set_index("pair", verify_integrity=True).reindex(pairs.index)
    base = base.drop(columns=["person", "campaign", "label", "split"]).add_prefix("base_")
    out = base.copy()
    out["lead_campaigns_per_person"] = pairs.groupby("person")["campaign"].transform("nunique")
    for col in ("lead_industry", "lead_country"):
        values = pairs[col].str.strip().str.lower()
        out[f"{col}_frequency"] = values.groupby(values).transform("size")
    for role, regex in {"founder": r"\b(?:founder|owner)\b",
                        "executive": r"\b(?:ceo|cto|chief|cfo|coo|cmo)\b",
                        "director": r"\b(?:director|head|vp|president)\b"}.items():
        out[f"lead_{role}"] = pairs["lead_title"].str.contains(regex, case=False).astype(int)
    messages = sequence_columns(data, pairs["campaign"].to_dict())
    if not messages.index.is_unique or set(messages.index) != set(pairs.index):
        raise ValueError("Sequence keys differ from pair keys")
    out = out.join(messages)
    activity = activity_columns(data)
    if not activity.empty:
        out = out.join(activity.reindex(pairs["person"]).set_axis(pairs.index))
    for col in ("base_followers_log", "base_headline_len", "base_summary_len", "base_n_own_posts",
                "base_reactions_log_mean", "base_title_len", "msg_length", "msg_quote"):
        if col in out:
            group = out[col].groupby(pairs["campaign"])
            out[f"rel_pct_{col}"] = group.rank(pct=True)
            out[f"rel_z_{col}"] = (out[col] - group.transform("mean")) / group.transform("std").replace(0, np.nan)
    return out.astype("float32").reset_index()
