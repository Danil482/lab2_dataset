"""Rank Kairos recipients with campaign-level, pairwise and boosted models

Use --model contextual for the offline ensemble with career and audience features

The offline model needs the full list of campaigns per person in the release
Use --mode single to score without other campaigns of the held-out person
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder

from kairos_outreach.audience import Audience, interactions
from kairos_outreach.context import audience_rarity, career_context, career_fields
from kairos_outreach.data import DATA_DIR, load_pairs, load_people, load_posts, load_profile
from kairos_outreach.features import MANAGER, SENIOR
from kairos_outreach.listwise import listwise_fit
from kairos_outreach.metric import campaign_counts, within_campaign_auc
from kairos_outreach.pairwise import pairwise_fit


def profile_fields(person, data):
    profile = load_profile(person, data)
    jobs = profile.get("fullPositions") or profile.get("position") or []
    job = jobs[0] if jobs else {}
    skills = profile.get("skills") or []
    return {
        **career_fields(profile, jobs),
        "followers_log": np.log1p(profile.get("followers") or 0),
        "premium": int(bool(profile.get("isPremium"))),
        "positions": len(jobs),
        "skills": len(skills),
        "schools": len(profile.get("educations") or []),
        "languages": len(profile.get("languages") or []),
        "headline": len(profile.get("headline") or ""),
        "summary": len(profile.get("summary") or ""),
        "endorsed": sum(s.get("endorsementsCount") or 0 for s in skills),
        "country": (profile.get("geo") or {}).get("countryCode"),
        "industry": job.get("companyIndustry"),
        "staff": job.get("companyStaffCountRange"),
        "start": (job.get("start") or {}).get("year"),
    }


def inputs(data, split, *, engagement=False):
    rows = load_pairs(data)
    rows = rows[rows.split.isin(["train", split])].reset_index(drop=True)
    rows.loc[rows.split.eq("test"), "label"] = np.nan
    rows = rows.join(load_people(data).set_index("person"), on="person", validate="m:1")
    if rows.groupby("person").split.nunique().max() > 1 or rows.duplicated(["person", "campaign"]).any():
        raise ValueError("Expected person-disjoint splits and unique person-campaign pairs")

    authors = rows.loc[rows.has_profile.eq(1), "person"].unique()
    profiles = pd.DataFrame.from_dict({a: profile_fields(a, data) for a in authors}, orient="index")
    posts = load_posts(data)
    feed = posts.groupby("author")
    profiles["posts"] = feed.size().reindex(authors, fill_value=0)
    profiles["latest"] = feed.posted_at.max() / 86_400_000
    own = posts[posts.own]
    profiles["latest_own"] = own.groupby("author").posted_at.max() / 86_400_000
    profiles["own_posts"] = own.groupby("author").size()
    profiles["reactions"] = np.log1p(own.reactions).groupby(own.author).mean()
    if engagement:
        from kairos_outreach.engagement import discussion, plan_features

        profiles["discussion"] = discussion(own)
        rows = rows.join(plan_features(rows, data))
    rows = rows.join(profiles, on="person", validate="m:1")
    rows["staff_min"] = pd.to_numeric(rows.staff.str.extract(r"(\d+)", expand=False))
    for name in ("title", "country", "industry"):
        rows[f"has_{name}"] = rows[f"lead_{name}"].str.strip().ne("").astype(int)
    for channel in ("email", "linkedin_invite", "linkedin_message"):
        rows[channel.removeprefix("linkedin_")] = rows.first_channel.eq(channel).astype(int)
    rows["free"] = rows.lead_email.eq("free").astype(int)
    rows["no_email"] = rows.lead_email.eq("none").astype(int)
    rows["senior"] = rows.lead_title.str.contains(SENIOR).astype(int)
    rows["manager"] = rows.lead_title.str.contains(MANAGER).astype(int)
    rows["title_len"] = rows.lead_title.str.len()
    return rows


def pair_blocks(rows, train, audience):
    flags = rows[["has_title", "has_industry", "has_country", "has_profile", "free",
                  "no_email", "invite", "message", "in_kairos"]]
    followers = (rows.followers_log.fillna(7.4) - 7.4).clip(-2.2, 3)
    lead = np.column_stack([
        flags, followers, followers.clip(upper=0), rows.has_title * rows.has_country,
        rows.has_title * rows.has_industry, rows.has_country * rows.has_industry,
        rows.has_title * rows.has_profile, rows.has_profile * rows.has_industry,
    ])
    profile = np.column_stack([
        rows.premium, rows.positions / 8, rows.skills / 30, rows.schools / 3, rows.languages / 3,
        rows.headline / 100, rows.summary / 1000, rows.posts.gt(0), np.log1p(rows.posts) / 3,
        np.log1p(rows.endorsed) / 5, rows.senior, rows.manager, rows.title_len / 30,
        rows.start.ge(2025), rows.staff_min.lt(11), rows.staff_min.gt(1000),
        rows.latest.gt(20000), rows.latest.gt(19500), rows.reactions / 4, rows.own_posts.gt(0),
    ])
    categories = rows[["lead_industry", "industry", "staff", "country", "lead_title"]].fillna("")
    fields = rows[["first_channel", "lead_email", "has_title", "has_industry", "has_country", "has_profile"]]
    categories["list_fields"] = fields.astype(str).agg("|".join, axis=1)
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=10).fit(categories[train])
    return [
        sparse.csr_matrix(lead), sparse.csr_matrix(np.nan_to_num(profile).clip(0, 2)),
        encoder.transform(categories), interactions(2 * lead, audience.campaign),
        interactions(2 * lead, audience.group),
    ]


def tree_features(rows, audience):
    base = rows[["email", "invite", "message", "first_step", "has_title", "has_country", "has_industry",
                 "has_profile", "free", "no_email", "in_kairos", "followers_log", "staff_min"]].copy()
    base["campaign_size"] = audience.overlap.diagonal()[audience.campaign]
    base["fields"] = 4 * rows.has_title + 2 * rows.has_industry + rows.has_country
    base["industry_match"] = rows.industry.eq(rows.lead_industry)
    base["singapore"] = rows.country.eq("SG")
    base["marketing"] = rows.lead_industry.eq("Marketing & Advertising")
    profile = rows[["premium", "positions", "skills", "schools", "languages", "headline", "summary",
                    "posts", "latest", "start", "endorsed", "title_len", "senior", "manager",
                    "reactions", "own_posts"]]
    return base, profile


def boosted_score(features, labels, train, campaign_size):
    weights = campaign_size.to_numpy()[train] ** .2
    tree = HistGradientBoostingClassifier(
        max_iter=85, learning_rate=.07, max_leaf_nodes=12, min_samples_leaf=18,
        l2_regularization=1, early_stopping=False, random_state=42,
    )
    tree.fit(features[train], labels, sample_weight=weights / weights.mean())
    return tree.decision_function(features[~train])


def predict_models(rows, train, offline, models, *, audience=None):
    """Fit the requested models, computing shared audience and feature blocks once"""
    if "contextual" in models and not offline:
        raise ValueError("The contextual model requires the offline campaign lists")
    if audience is None:
        audience = Audience.from_rows(rows, train)
    base, profile = tree_features(rows, audience)
    labels = rows.label.to_numpy()[train]
    campaigns = rows.campaign.to_numpy()[train]
    blocks = pair_blocks(rows, train, audience) if any(k != "boost" for k in models) else []
    if offline:
        context, other = audience.offline(rows, train)
        base = base.join(context)
        if blocks:
            blocks.extend(audience.offline_blocks(context, other))

    def boost(*extra):
        features = np.column_stack([base, profile, *extra]).astype(float)
        return boosted_score(features, labels, train, base.campaign_size)

    def design():
        matrix = sparse.hstack(blocks, format="csr")
        return matrix[train], matrix[~train]

    result = {}
    if "boost" in models or "blend" in models:
        result["boost"] = boost()
    if "pairwise" in models or "blend" in models:
        fit, held = design()
        beta = pairwise_fit(fit, labels, campaigns, penalty=24, exponent=.6)
        result["pairwise"] = held @ beta
    if "blend" in models:
        result["blend"] = .75 * result["pairwise"] + .25 * result["boost"]
    if "contextual" in models:
        extra = (career_context(rows, train), audience_rarity(rows, train, audience, other))
        for values in extra:
            blocks.extend([sparse.csr_matrix(values), interactions(values, audience.group)])
        fit, held = design()
        listwise = listwise_fit(fit, labels, campaigns)
        pairwise = pairwise_fit(fit, labels, campaigns, penalty=8, exponent=.7)
        result["contextual"] = held @ (.6 * listwise + .2 * pairwise) + .2 * boost(*extra)
    return {name: result[name] for name in models}


def predict(rows, train, offline, model="blend"):
    return predict_models(rows, train, offline, (model,))[model]


def cross_validate(rows, offline, seed, model):
    people = np.unique(rows.person)
    total = np.zeros(2)
    for _, held in KFold(4, shuffle=True, random_state=seed).split(people):
        train = ~rows.person.isin(people[held]).to_numpy()
        score = predict(rows, train, offline, model)
        counts = campaign_counts(rows.label[~train], score, rows.campaign[~train])
        total += counts[["concordant", "twos"]].sum().to_numpy()
    print(f"{seed=} pooled within-fold AUC {total[0] / total[1]:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--mode", choices=["offline", "single"], default="offline")
    parser.add_argument("--model", choices=["blend", "pairwise", "boost", "contextual"], default="blend")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--cv", type=int, nargs="+", metavar="SEED", help="Run four train folds per seed")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    offline = args.mode == "offline"
    if args.model == "contextual" and not offline:
        parser.error("--model contextual requires --mode offline")
    if args.cv:
        rows = inputs(args.data, "train")
        for seed in args.cv:
            cross_validate(rows, offline, seed, args.model)
        return
    rows = inputs(args.data, args.split)
    train = rows.split.eq("train").to_numpy()
    held = rows[~train]
    score = predict(rows, train, offline, args.model)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite prediction")
    if args.split == "val":
        print(f"val AUC {within_campaign_auc(held.label, score, held.campaign):.6f}")
    name = args.mode if args.model == "blend" else f"{args.mode}_{args.model}"
    output = args.output or Path(__file__).parent / "results" / "predictions" / f"{name}_{args.split}.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    held[["pair"]].assign(score=score).to_csv(output, index=False)
    print(f"Wrote {len(held)} predictions to {output}")


if __name__ == "__main__":
    main()
