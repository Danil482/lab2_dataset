"""Campaign reply ranking. Fit on train, choose on validation, score the winner on test."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from baseline import SETTINGS
from kairos_outreach.data import DATA_DIR, load_pairs, load_people, load_profile, load_sequences
from kairos_outreach.features import build
from kairos_outreach.metric import campaign_counts, within_campaign_auc_ci


def clean(text):
    return re.sub(r"⟨[^⟩]*⟩|https?://\S+|\b[A-Z]+_\d+\b", " ", text or "")


def documents(root, pairs):
    profiles, posts = {}, {}
    for row in load_people(root).itertuples():
        if not row.has_profile:
            continue
        key = row.person
        profile = load_profile(key, root)
        profiles[key] = " ".join(clean(profile.get(k)) for k in ("headline", "summary"))
        feed = json.loads((root / "posts" / f"{key}.json").read_text())
        own = [p for p in feed["posts"] if (p.get("author") or {}).get("code") == key]
        own.sort(key=lambda p: p.get("postedDateTimestamp") or 0, reverse=True)
        posts[key] = " ".join(clean(p.get("text"))[:1200] for p in own[:8])

    steps = load_sequences(root)
    plan = (steps["subject"].fillna("") + " " + steps["text"].fillna(""))
    plan = plan.groupby(steps["pair"]).agg(" ".join)
    return pd.DataFrame({
        "role": (pairs.lead_title + " " + pairs.lead_industry).map(clean),
        "profile": pairs.person.map(profiles).fillna(""),
        "posts": pairs.person.map(posts).fillna(""),
        "plan": pairs.pair.map(plan).fillna(""),
    })


def language_features(docs, train, labels):
    # Shared vocabulary makes dot products between fields comparable.
    vectorizer = TfidfVectorizer(min_df=3, max_features=40000, sublinear_tf=True,
                                 ngram_range=(1, 2), dtype=np.float32)
    vectorizer.fit(pd.concat([field[train] for _, field in docs.items()]))
    vectors = {name: vectorizer.transform(field) for name, field in docs.items()}
    features = pd.DataFrame(index=docs.index)
    for name in ("role", "profile", "posts"):
        features[name + "_match"] = np.asarray(
            vectors[name].multiply(vectors["plan"]).sum(axis=1)).ravel()
        features[name + "_words"] = docs[name].str.count(r"\b\w+\b")
    for mark in ("?", "!", "#"):
        features["posts_" + mark] = docs.posts.str.count(re.escape(mark))
    features["plan_words"] = docs.plan.str.count(r"\b\w+\b")
    x = vectors["role"] + vectors["profile"] + vectors["posts"]
    linear = LogisticRegression(alpha=4.0, class_weight="balanced", max_iter=500)
    linear.fit(x[train], labels[train])
    return features, linear.decision_function(x[~train])


def profile_details(root, pairs):
    rows = {}
    for row in load_people(root).itertuples():
        if not row.has_profile:
            continue
        profile = load_profile(row.person, root)
        positions = profile.get("fullPositions") or []
        job = positions[0] if positions else {}
        staff = re.search(r"\d+", str(job.get("companyStaffCountRange") or "").replace(",", ""))
        detail = {k: len(profile.get(k) or []) for k in (
            "certifications", "volunteering", "honors", "supportedLocales", "projects", "publications")}
        detail.update(creator=int(bool(profile.get("isCreator"))),
                      staff_min=int(staff.group()) if staff else np.nan,
                      description_len=len(job.get("description") or ""),
                      active_roles=sum(not (p.get("end") or {}).get("year") for p in positions))
        rows[row.person] = detail
    return pairs[["person"]].join(pd.DataFrame.from_dict(rows, orient="index"), on="person").drop(
        columns="person")


def candidates(root, table):
    train = table.split.eq("train").to_numpy()
    labels = table.label.to_numpy()
    x = table.drop(columns=["pair", "campaign", "person", "label", "split"])
    baseline = HistGradientBoostingClassifier(**SETTINGS).fit(x[train], labels[train])
    scores = pd.DataFrame(index=table.index[~train])
    scores["baseline"] = baseline.predict_proba(x[~train])[:, 1]
    pairs = load_pairs(root).set_index("pair", drop=False).loc[table.pair].reset_index(drop=True)
    text, linear = language_features(documents(root, pairs), train, labels)
    rich = pd.concat([x, text, profile_details(root, pairs)], axis=1)
    expanded = HistGradientBoostingClassifier(**SETTINGS).fit(rich[train], labels[train])
    scores["expanded"] = expanded.predict_proba(rich[~train])[:, 1]
    for name, frame in [("numeric", x), ("matched", pd.concat([x, text], axis=1))]:
        model = CatBoostClassifier(iterations=350, depth=5, learning_rate=0.045,
                                   l2_leaf_reg=6, random_seed=42, verbose=False,
                                   allow_writing_files=False, thread_count=4)
        model.fit(frame[train], labels[train])
        scores[name] = model.predict_proba(frame[~train])[:, 1]
    scores["language"] = linear
    ranks = scores.groupby([table.split, table.campaign]).rank(pct=True)
    scores["blend"] = 0.75 * ranks.matched + 0.25 * ranks.language
    return scores


def measure(rows, scores):
    auc, low, high, n = within_campaign_auc_ci(rows.label, scores, rows.campaign)
    if not np.isfinite(auc):
        raise ValueError("No campaign has comparable pairs")
    return dict(auc=auc, low=float(low), high=float(high), campaigns=n)


def paired_comparison(rows, selected, reference):
    a = campaign_counts(rows.label, selected, rows.campaign)
    b = campaign_counts(rows.label, reference, rows.campaign)
    delta = (a.concordant - b.concordant).to_numpy()
    weights = a.twos.to_numpy()
    draws = np.random.default_rng(42).integers(len(a), size=(1000, len(a)))
    changes = delta[draws].sum(axis=1) / weights[draws].sum(axis=1)
    lo, hi = np.percentile(changes, [2.5, 97.5])
    return dict(low=float(lo), high=float(hi), comparisons=int(weights.sum()),
                largest_share=float(weights.max() / weights.sum()))


def profile_diagnostic(test, scores, winner):
    results = {}
    for available, rows in test.groupby("has_profile"):
        counts = campaign_counts(rows.label, scores.loc[rows.index, winner], rows.campaign)
        reference = campaign_counts(rows.label, scores.loc[rows.index, "baseline"], rows.campaign)
        n = int(counts.twos.sum())
        if n:
            results["Available" if available else "Missing"] = dict(
                pairs=len(rows), replies=int(rows.label.sum()), comparisons=n,
                selected=float(counts.concordant.sum() / n),
                baseline=float(reference.concordant.sum() / n))
    return results


def run(root, out):
    table = build(root).reset_index(drop=True)
    if table.groupby("person").split.nunique().max() != 1 or table.pair.duplicated().any():
        raise ValueError("Invalid person split or duplicate pair")
    scores = candidates(root, table)
    val = table[table.split == "val"]
    test = table[table.split == "test"]
    validation = {name: measure(val, scores.loc[val.index, name]) for name in scores}
    winner = max(validation, key=lambda name: validation[name]["auc"])
    report = dict(validation=validation, winner=winner,
                  profiles=profile_diagnostic(test, scores, winner),
                  difference=paired_comparison(test, scores.loc[test.index, winner],
                                               scores.loc[test.index, "baseline"]),
                  test=measure(test, scores.loc[test.index, winner]),
                  reference_test=measure(test, scores.loc[test.index, "baseline"]))
    pred = table.loc[scores.index, ["pair"]].assign(score=scores[winner])
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / "predictions" / "solution.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    print(json.dumps(run(args.data, Path("results")), indent=2))
