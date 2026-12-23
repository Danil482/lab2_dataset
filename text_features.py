import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from kairos_outreach.data import (
    DATA_DIR,
    load_campaigns,
    load_pairs,
    load_profile,
    load_sequences,
)


def similarities(df):
    fields = ["title", "profile", "posts"]
    docs = (
        df[["message", *fields]]
        .fillna("")
        .apply(lambda col: col.str.replace(r"⟨[^⟩]*⟩", " ", regex=True).str.strip())
    )

    train = df["split"].eq("train")
    people = df.loc[train].drop_duplicates("person").index
    corpus = pd.concat(
        [
            docs.loc[train, "message"].drop_duplicates(),
            *[docs.loc[people, field] for field in fields],
        ]
    )
    vectorizer = TfidfVectorizer(
        min_df=3, sublinear_tf=True, max_features=40000, stop_words="english"
    ).fit(corpus)

    def vectors(field):
        codes, strings = pd.factorize(docs[field])
        return vectorizer.transform(strings)[codes]

    messages = vectors("message")
    result = pd.DataFrame(index=df.index)
    for field in fields:
        source = vectors(field)
        cosine = np.asarray(messages.multiply(source).sum(axis=1)).ravel()
        cosine[(source.getnnz(axis=1) == 0) | (messages.getnnz(axis=1) == 0)] = np.nan
        result[f"cos_{field}"] = cosine
        result[f"missing_{field}"] = docs[field].eq("").astype(int)
    return result


def prepare(table):
    pairs = load_pairs().set_index("pair")
    df = table[["pair", "split", "person", "campaign", "first_step", "has_profile"]].copy()
    df["title"] = df["pair"].map(pairs["lead_title"])
    profiles, posts = {}, {}
    for person in df.loc[df.has_profile.eq(1), "person"].unique():
        profile = load_profile(person)
        profiles[person] = " ".join(profile.get(k) or "" for k in ("headline", "summary"))
        feed = json.loads((DATA_DIR / "posts" / f"{person}.json").read_text(encoding="utf-8"))
        posts[person] = " ".join(
            post.get("text") or ""
            for post in feed["posts"]
            if (post.get("author") or {}).get("code") == person
        )[:6000]
    df["profile"] = df.person.map(profiles)
    df["posts"] = df.person.map(posts)

    def first_steps(steps, key):
        index = pd.MultiIndex.from_arrays([df[key], df["first_step"]])
        lookup = steps.set_index([key, "step"])
        if not lookup.index.is_unique:
            raise ValueError(f"Duplicate step for {key}")
        return lookup.loc[index].set_axis(df.index)

    seq = first_steps(load_sequences(), "pair")
    plans = pd.DataFrame(
        [
            dict(step, campaign=campaign)
            for campaign, steps in load_campaigns().items()
            for step in steps
        ]
    )
    templates = first_steps(plans, "campaign")
    df["message"] = (seq.subject.fillna("") + " " + seq.text.fillna("")).str.strip()
    template = (
        templates.subject_template.fillna("") + " " + templates.body_template.fillna("")
    ).str.strip()
    extra = pd.DataFrame(index=df.index)
    extra["message_length"] = df.message.str.len()
    extra["length_delta"] = extra.message_length - template.str.len()
    extra["quotes"] = df.message.str.count("⟨QUOTE⟩")
    recorded = df["pair"].map(pairs["first_channel"])
    if recorded.isna().any() or seq["channel"].isna().any():
        raise ValueError("Missing first contact channel")
    return df, extra, seq["channel"].ne(recorded)
