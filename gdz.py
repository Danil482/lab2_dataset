import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Inside one outreach campaign, who replies?

    - **Task:** rank the people of one campaign by their chance to reply
    - **Metric:** AUC inside a campaign (0.5 = random order)
    - **Data:** 27,495 (person, campaign) pairs, 647 replies, 85 campaigns
    - **Rule:** a feature group counts only if its interval against the baseline is above zero
    - **Caution:** val holds 59 replies, so small gains can be noise
    """)


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data

    - **Pairs:** who was contacted, in which campaign, and whether they replied
    - **Campaigns:** message templates of every step
    - **People:** LinkedIn profiles and posts published before the first message
    - **Split:** 8 : 1 : 1 by person, so nobody is in both train and test
    """)


@app.cell
def _():
    import pandas as pd
    import numpy as np
    import hashlib
    import pickle
    import os

    from collections import defaultdict
    from pathlib import Path
    from sklearn.ensemble import HistGradientBoostingClassifier

    return Path, np, pd


@app.cell
def _():
    from kairos_outreach.data import DATA_DIR

    return (DATA_DIR,)


@app.cell
def _():
    from kairos_outreach.data import load_pairs

    pairs = load_pairs()
    return (pairs,)


@app.cell
def _():
    from kairos_outreach.data import load_campaigns

    plans = load_campaigns()
    return (plans,)


@app.cell
def _(DATA_DIR, Path):
    import json

    from kairos_outreach.data import load_posts

    posts = load_posts()

    # load_posts() gives only the text length, so read the text in the same order
    if "text" not in posts:
        posts["text"] = [
            p.get("text") or ""
            for path in sorted((Path(DATA_DIR) / "posts").glob("AUTHOR_*.json"))
            for p in json.loads(path.read_text(encoding="utf-8"))["posts"]
        ]
    return (posts,)


@app.cell
def _():
    from kairos_outreach.data import load_sequences

    steps = load_sequences()


@app.cell
def _():
    from kairos_outreach.data import load_people, load_profile

    people = load_people().set_index("person")
    authors = [p for p, row in people.iterrows() if row["has_profile"]]
    profiles = {a: load_profile(a) for a in authors}
    return (profiles,)


@app.cell
def _(mo):
    from sentence_transformers import SentenceTransformer
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
    MAX_SEQ_LENGTH = 256

    @mo.cache
    def get_embedding_model(
        model_name=EMBEDDING_MODEL, max_seq_length=MAX_SEQ_LENGTH
    ) -> SentenceTransformer:

        model = SentenceTransformer(
            model_name,
            device=device,
        )
        model.max_seq_length = max_seq_length

        return model

    mo.stat(value=device, label="Device", bordered=True)
    return (get_embedding_model,)


@app.cell
def _(get_embedding_model):
    get_embedding_model()


@app.cell
def _(DATA_DIR, Path):
    embedding_cache_dir = Path(DATA_DIR) / "embedding_cache"


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Baseline

    - **Model:** gradient boosting
    - **Inputs:** numbers only: first contact, lead fields, profile and post counters
    - **No reading:** no text is understood, no media is used
    - **Reference score:** every experiment below is compared with it
    """)


@app.cell
def _():
    KEYS = [
        "pair",
        "person",
        "campaign",
        "split",
        "label",
    ]
    SETTINGS = dict(
        max_iter=300,
        learning_rate=0.03,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        random_state=42,
    )
    return KEYS, SETTINGS


@app.cell
def _(mo):
    with mo.persistent_cache("base_table"):
        from kairos_outreach.features import build

        base = build()
    return (base,)


@app.cell
def _(pd):
    def add_features(base, joinable):
        """Join extra numeric columns. Each frame is indexed like `base` (row number)."""
        if isinstance(joinable, (pd.DataFrame, pd.Series)):
            joinable = [joinable]
        table = base
        for extra in joinable:
            extra = extra.to_frame() if isinstance(extra, pd.Series) else extra
            if not extra.index.is_unique or not extra.index.isin(base.index).all():
                raise ValueError(
                    "Index each joinable frame by the row number of `base`, "
                    "one row per pair. Otherwise the join gives NaN or wrong rows."
                )
            table = table.join(extra.astype(float))
        new_cols = [c for c in table.columns if c not in base.columns]
        return table, new_cols

    return (add_features,)


@app.cell
def _(np):
    def predict_score(model, X):
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]
        return np.asarray(model.predict(X)).ravel()

    return (predict_score,)


@app.cell
def _(KEYS, SETTINGS, predict_score):
    # def fit_score(table):
    #     """Fit on train. Return the model, its columns and the scored val/test rows."""
    #     from catboost import CatBoostRanker

    #     cols = [c for c in table.columns if c not in KEYS]
    #     train_rows = table[table["split"] == "train"]
    #     model = CatBoostRanker(
    #         loss_function="PairLogit",
    #         iterations=300,
    #         learning_rate=0.03,
    #         depth=4,
    #         random_seed=42,
    #         verbose=0,
    #         allow_writing_files=False,
    #         task_type="GPU",
    #         devices="0",
    #     ).fit(
    #         train_rows[cols].to_numpy(),
    #         train_rows["label"],
    #         group_id=train_rows["campaign"],

    #     scored = table[table["split"] != "train"].copy()
    #     scored["score"] = model.predict(scored[cols].to_numpy())

    #     return model, cols, scored

    def fit_score(table):
        from sklearn.ensemble import HistGradientBoostingClassifier

        train_rows = table[table["split"] == "train"]

        # pick numeric feature columns
        cols = [
            c for c in table.columns if c not in KEYS and table[c].dtype.kind in "ifb"
        ]

        model = HistGradientBoostingClassifier(**SETTINGS).fit(
            train_rows[cols], train_rows["label"]
        )

        scored = table[table["split"] != "train"].copy()
        # scored["score"] = model.predict_proba(scored[cols])[:, 1]
        scored["score"] = predict_score(model, scored[cols])
        return model, cols, scored

    return (fit_score,)


@app.cell
def _(base, fit_score):
    baseline_scored = fit_score(base)[2]
    return (baseline_scored,)


@app.cell
def _(np):
    def bootstrap_ci(diff, twos, n_boot=1000, seed=42):
        """Ratio sum(diff)/sum(twos) and its 95% interval over resampled campaigns."""
        diff, twos = np.asarray(diff), np.asarray(twos)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        boot = diff[draws].sum(axis=1) / twos[draws].sum(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return diff.sum() / twos.sum(), lo, hi

    def concordant(rows, score):
        from kairos_outreach.metric import campaign_counts

        return campaign_counts(rows["label"], score, rows["campaign"])

    return bootstrap_ci, concordant


@app.cell
def _(baseline_scored, bootstrap_ci, concordant, mo):
    def auc_stats(scored):
        from kairos_outreach.metric import within_campaign_auc_ci

        stats = []
        for part in ("val", "test"):
            rows = scored[scored["split"] == part]
            ref = baseline_scored[baseline_scored["split"] == part]
            auc, lo, hi, _n = within_campaign_auc_ci(
                rows["label"], rows["score"], rows["campaign"]
            )
            new = concordant(rows, rows["score"])
            old = concordant(ref, ref["score"])
            delta, d_lo, d_hi = bootstrap_ci(
                new["concordant"] - old["concordant"], new["twos"]
            )
            direction = None
            if round(delta, 4) != 0:
                direction = "increase" if delta > 0 else "decrease"
            stats.append(
                mo.stat(
                    value=f"{auc:.4f} ({lo:.4f}, {hi:.4f})",
                    label=f"{part.upper()} AUC",
                    caption=f"{delta:+.4f} vs baseline ({d_lo:+.4f}, {d_hi:+.4f})",
                    direction=direction,
                    bordered=True,
                )
            )
        return mo.hstack(stats)

    return (auc_stats,)


@app.cell
def _(
    add_features,
    base,
    baseline_scored,
    bootstrap_ci,
    concordant,
    fit_score,
    mo,
):
    def conclude(joinable, tested, parts=("val",)):
        """Takeaway slide, with the verdict computed from this run."""
        table, _new_cols = add_features(base, joinable)
        scored = fit_score(table)[2]

        lines = ["### Takeaway", "", f"- **Tested:** {tested}"]
        for part in parts:
            rows = scored[scored["split"] == part]
            ref = baseline_scored[baseline_scored["split"] == part]
            new = concordant(rows, rows["score"])
            old = concordant(ref, ref["score"])
            delta, lo, hi = bootstrap_ci(
                new["concordant"] - old["concordant"], new["twos"]
            )
            if lo > 0:
                verdict = "helps"
            elif hi < 0:
                verdict = "hurts"
            else:
                verdict = "no clear effect"
            lines.append(
                f"- **{part.upper()}:** {delta:+.4f} AUC vs baseline "
                f"({lo:+.4f}, {hi:+.4f}): **{verdict}**"
            )
        return mo.md("\n".join(lines))

    return (conclude,)


@app.cell
def _(bootstrap_ci, concordant, np, pd, predict_score):
    def categorize(importance, ci_low):
        if ci_low <= 0:
            return "not significant"
        if importance >= 0.01:
            return "useful"
        if importance >= 0.003:
            return "modest"
        return "marginal"

    def importance_table(model, cols, val, new_cols, n_repeats=10, seed=42):
        """Drop in AUC inside a campaign when a column is shuffled inside each campaign.

        Only the new columns are shuffled, plus all of them together, because
        correlated columns share credit and each one alone can look useless.
        """
        X = val[cols].to_numpy()
        base_counts = concordant(val, val["score"])
        rng = np.random.default_rng(seed)
        codes = pd.factorize(val["campaign"])[0]
        by_campaign = np.argsort(codes, kind="stable")

        # One row order per repeat, mixing rows only within their campaign.
        orders = np.empty((n_repeats, len(val)), dtype=int)
        for order in orders:
            order[by_campaign] = np.lexsort((rng.random(len(val)), codes))

        groups = {name: [name] for name in new_cols}
        if len(new_cols) > 1:
            groups["ALL NEW COLUMNS together"] = new_cols

        result = []
        for name, members in groups.items():
            idx = [cols.index(c) for c in members]
            shuffled = np.tile(X, (n_repeats, 1))
            shuffled[:, idx] = X[orders.ravel()][:, idx]
            # One predict call for all repeats.
            # scores = model.predict(shuffled).reshape(n_repeats, -1)
            scores = predict_score(model, shuffled).reshape(n_repeats, -1)
            mean_conc = (
                sum(concordant(val, s)["concordant"] for s in scores) / n_repeats
            )
            imp, lo, hi = bootstrap_ci(
                base_counts["concordant"] - mean_conc, base_counts["twos"]
            )
            result.append((name, imp, lo, hi, categorize(imp, lo)))

        columns = ["feature", "importance", "ci_low", "ci_high", "category"]
        return (
            pd.DataFrame(result, columns=columns)
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    return (importance_table,)


@app.cell
def _(add_features, auc_stats, base, fit_score, importance_table, mo):
    def train(joinable=()):
        table, new_cols = add_features(base, joinable)
        model, cols, scored = fit_score(table)
        if new_cols:
            # Importance on val only: test stays for the final report.
            val = scored[scored["split"] == "val"]
            imp = importance_table(model, cols, val, new_cols)
            details = mo.ui.table(imp, selection=None)
        else:
            details = mo.md("No new columns, so there is no importance to show.")
        return mo.vstack([mo.center(auc_stats(scored)), details])

    return (train,)


@app.cell
def _(train):
    train()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Profile features

    - **Question:** does the LinkedIn profile say who will reply?
    - **Four ideas:** message fit, company size, skills, career variety
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Message vs. career history

    **Hypothesis:** people reply more when the first message is close to their work.

    - Compare the **subject** with the industry of recent positions
    - Compare the **body** with the job title of recent positions
    - Look at the two latest positions
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Positions embeddings
    """)


@app.cell
def _():
    import re

    _TAG_RE = re.compile(r"⟨([^⟩]+)⟩")
    _WS_RE = re.compile(r"\s+")

    _PROFILE_TAG_CANON = {
        "AUTHOR": "the author",
        "PERSON": "a colleague",
        "ORG": "a company",
        "HANDLE": "a social profile",
        "EMAIL": "an email address",
        "PHONE": "a phone number",
        "URL": "a website",
        "ROLE": "a specialist",
        "LOCATION": "a city",
        "ADDRESS": "an address",
        "FILE": "a document",
        "DETAIL": "a specific detail",
        "QUOTE": "a quoted excerpt",
        "RECIPIENT": "the member",
        "RECIPIENT_ORG": "their company",
        "RECIPIENT_TITLE": "their role",
        "RECIPIENT_INDUSTRY": "their industry",
        "SENDER": "an organization",
    }

    _CAMPAIGN_TAG_CANON = {
        "RECIPIENT": "you",
        "RECIPIENT_ORG": "your company",
        "RECIPIENT_TITLE": "your role",
        "RECIPIENT_INDUSTRY": "your industry",
        "SENDER": "our team",
        "PERSON": "a colleague",
        "AUTHOR": "the author",
        "ORG": "an organization",
        "ROLE": "a specialist",
        "LOCATION": "your region",
        "QUOTE": "your recent post",
        "DETAIL": "a specific detail",
        "HANDLE": "a social handle",
        "EMAIL": "an email address",
        "PHONE": "a phone number",
        "URL": "a link",
        "ADDRESS": "a street address",
        "FILE": "an attached document",
    }

    def _make_cleaner(canon_map: dict[str, str]):
        # Longest keys first so RECIPIENT_TITLE matches before RECIPIENT
        sorted_keys = sorted(canon_map, key=len, reverse=True)

        def _replace(match: re.Match) -> str:
            inner = match.group(1)
            for key in sorted_keys:
                if inner == key or inner.startswith(f"{key}_"):
                    return canon_map[key]
            return "something"

        def _clean(text: str | None) -> str:
            if not isinstance(text, str) or not text:
                return ""
            out = _TAG_RE.sub(_replace, text)
            return _WS_RE.sub(" ", out).strip()

        return _clean

    clean_profile = _make_cleaner(_PROFILE_TAG_CANON)
    clean_campaign = _make_cleaner(_CAMPAIGN_TAG_CANON)
    return clean_campaign, clean_profile


@app.cell
def _(clean_profile, np, pd):
    def parse_profile_position(
        position,
    ) -> tuple[str, str, str, float, float, bool]:

        title = clean_profile(position.get("title") or "")
        description = clean_profile(position.get("description") or "")
        industry = clean_profile(position.get("companyIndustry") or "")

        def TIMESTAMP(d):
            if not isinstance(d, dict) or d.get("year") is None:
                return np.nan

            try:
                year = int(d["year"])

                month = d.get("month")
                day = d.get("day")

                month = 1 if month is None else int(month)
                day = 1 if day is None else int(day)

                # LinkedIn uses 0 for unspecified months and days.
                month = month or 1
                day = day or 1

                return pd.Timestamp(
                    year=year,
                    month=month,
                    day=day,
                ).value

            except (TypeError, ValueError, OverflowError):
                return np.nan

        start_raw = position.get("start")
        end_raw = position.get("end")

        start_ts = TIMESTAMP(start_raw)
        end_ts = TIMESTAMP(end_raw)

        # Preserve the raw distinction between a missing end
        # and an end date that could not be parsed.
        end_is_none = end_raw is None

        return (
            industry,
            title,
            description,
            start_ts,
            end_ts,
            end_is_none,
        )

    return (parse_profile_position,)


@app.cell
def _(get_embedding_model, mo, np, parse_profile_position, profiles):
    @mo.persistent_cache
    def get_profile_positions_embeddings():
        from itertools import chain
        from collections import defaultdict

        profile_positions = [
            (key, *parse_profile_position(pos))
            for key, profile in profiles.items()
            for pos in (profile.get("fullPositions") or [])
        ]

        industry_texts = [
            industry for (_, industry, _, _, _, _, _) in profile_positions
        ]

        title_texts = [title for (_, _, title, _, _, _, _) in profile_positions]

        description_texts = [
            description for (_, _, _, description, _, _, _) in profile_positions
        ]

        model = get_embedding_model()

        industry_embeddings = model.encode(
            industry_texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        title_embeddings = model.encode(
            title_texts,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        description_embeddings = model.encode(
            description_texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        def mask_empty_embeddings(texts, embeddings):
            embeddings = np.asarray(
                embeddings,
                dtype=np.float32,
            ).copy()

            missing = np.array(
                [not isinstance(text, str) or not text.strip() for text in texts]
            )

            embeddings[missing] = np.nan

            return embeddings

        industry_embeddings = mask_empty_embeddings(industry_texts, industry_embeddings)

        title_embeddings = mask_empty_embeddings(title_texts, title_embeddings)

        description_embeddings = mask_empty_embeddings(
            description_texts, description_embeddings
        )

        result = defaultdict(list)

        for (
            (key, _, _, _, start_ts, end_ts, end_is_none),
            i_emb,
            t_emb,
            d_emb,
        ) in zip(
            profile_positions,
            industry_embeddings,
            title_embeddings,
            description_embeddings,
        ):
            result[key].append(
                (
                    i_emb,
                    t_emb,
                    d_emb,
                    start_ts,
                    end_ts,
                    end_is_none,
                )
            )

        return result

    return (get_profile_positions_embeddings,)


@app.cell
def _(get_profile_positions_embeddings):
    profile_positions_embeddings = get_profile_positions_embeddings()
    return (profile_positions_embeddings,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Campaign embeddings
    """)


@app.cell
def _(clean_campaign):
    def parse_campaign(position) -> tuple[str, str]:
        subject = clean_campaign(position.get("subject_template") or "")
        body = clean_campaign(position.get("body_template") or "")

        return subject, body

    return


@app.cell
def _(clean_campaign, get_embedding_model, mo, np, plans):
    @mo.persistent_cache
    def get_campaign_step_embeddings():

        rows = []

        for campaign, steps in plans.items():
            # Each campaign should contain a list of step dictionaries.
            if isinstance(steps, dict):
                steps = steps.get("steps", [])

            for step in steps:
                subject = clean_campaign(step.get("subject_template") or "")

                body = clean_campaign(step.get("body_template") or "")

                rows.append(
                    (
                        campaign,
                        int(step["step"]),
                        subject,
                        body,
                    )
                )

        subject_texts = [x[2] for x in rows]
        body_texts = [x[3] for x in rows]

        model = get_embedding_model()

        subject_embeddings = model.encode(
            subject_texts,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        body_embeddings = model.encode(
            body_texts,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        def mask_empty_embeddings(texts, embeddings):
            embeddings = np.asarray(
                embeddings,
                dtype=np.float32,
            ).copy()

            missing = np.array(
                [not isinstance(text, str) or not text.strip() for text in texts]
            )

            embeddings[missing] = np.nan

            return embeddings

        # Do not treat empty text as semantic information.
        subject_embeddings = mask_empty_embeddings(
            subject_texts,
            subject_embeddings,
        )

        body_embeddings = mask_empty_embeddings(
            body_texts,
            body_embeddings,
        )

        result = {}

        for (
            (campaign, step, _, _),
            subject_emb,
            body_emb,
        ) in zip(
            rows,
            subject_embeddings,
            body_embeddings,
        ):
            if campaign not in result:
                result[campaign] = {}

            result[campaign][step] = np.stack(
                [
                    subject_emb,
                    body_emb,
                ]
            )

        return result

    return (get_campaign_step_embeddings,)


@app.cell
def _(get_campaign_step_embeddings):
    campaign_step_embeddings = get_campaign_step_embeddings()
    return (campaign_step_embeddings,)


@app.cell
def _(np):

    PROFILE_PC_FEATURES = {
        "most_recent_start": lambda v: (
            v[..., 0] if v.shape[-1] >= 1 else np.full((2, 3), np.nan)
        ),
        "second_most_recent_start": lambda v: (
            v[..., 1] if v.shape[-1] >= 2 else np.full((2, 3), np.nan)
        ),
        # "third_most_recent_start": lambda v: (
        #     v[..., 2] if v.shape[-1] >= 3 else np.full((2, 3), np.nan)
        # ),
        # "max": lambda v: (
        #     np.max(v[..., :], axis=-1)
        # ),
    }
    return (PROFILE_PC_FEATURES,)


@app.cell
def _(
    PROFILE_PC_FEATURES,
    campaign_step_embeddings,
    np,
    pairs,
    pd,
    profile_positions_embeddings,
):
    def _():
        SIMILARITY_NAMES = [
            "subject_industry",
            "subject_title",
            "subject_description",
            "body_industry",
            "body_title",
            "body_description",
        ]

        result = []
        for _, pair in pairs.iterrows():
            person = str(pair["person"])
            campaign = str(pair["campaign"])

            person_positions = profile_positions_embeddings.get(person, [])

            person_positions = [x for x in person_positions if np.isfinite(x[3])]

            person_positions.sort(
                key=lambda x: x[3],
                reverse=True,
            )

            if not person_positions:
                result.append({})
                continue

            positions = np.asarray([x[:3] for x in person_positions])

            first_step = pair["first_step"]

            if pd.isna(first_step):
                result.append({})
                continue

            first_step = int(first_step)

            campaign_vector = campaign_step_embeddings.get(campaign, {}).get(first_step)

            if campaign_vector is None:
                result.append({})
                continue

            CHOSEN = {}

            if positions.shape[0] == 0:
                result.append({})
                continue

            similarities = (positions @ campaign_vector.T).T

            current = {
                k: f(similarities).flatten() for k, f in PROFILE_PC_FEATURES.items()
            }

            result.append(
                {
                    f"position_campaign_sim_{SIMILARITY_NAMES[i]}_{k}": c[i]
                    for k, c in current.items()
                    for i in [0, 4]
                    # if f"profile_pc_sim_{k}_{i}" not in CHOSEN
                }
            )

        return result

    profile_pc_features = pd.DataFrame(
        _(),
        index=pairs.index,
    )
    return (profile_pc_features,)


@app.cell
def _(profile_pc_features, train):
    train([profile_pc_features])


@app.cell(hide_code=True)
def _(conclude, profile_pc_features):
    conclude(
        [profile_pc_features],
        "message similarity to the two latest positions",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Company size

    **Hypothesis:** the size of a person's employers reflects career path and seniority.

    - Size of the latest company
    - Average size over the career
    - Number of positions with a known size
    - Job tenure is prepared in the code, but switched off
    """)


@app.cell
def _(np, pd):
    def parse_profile_position_staff_months(position):
        """Return (tenure_months, company_size, start_ts).

        company_size : lower bound of companyStaffCountRange, or NaN.
        tenure_months: start -> end (or 2027-01 if no end), or NaN.
        """
        raw = (position.get("companyStaffCountRange") or "").replace(",", "")
        raw = raw.split("-")[0].strip(" +")
        staff = int(raw) if raw.isdigit() else np.nan

        def TIMESTAMP(d):
            if not isinstance(d, dict) or d.get("year") is None:
                return np.nan

            try:
                year = int(d["year"])

                month = d.get("month")
                day = d.get("day")

                month = 1 if month is None else int(month)
                day = 1 if day is None else int(day)

                # LinkedIn uses 0 for unspecified months and days.
                month = month or 1
                day = day or 1

                return pd.Timestamp(
                    year=year,
                    month=month,
                    day=day,
                ).value

            except (TypeError, ValueError, OverflowError):
                return np.nan

        start_raw = position.get("start")
        end_raw = position.get("end")

        start_ts = TIMESTAMP(start_raw)
        end_ts = (
            pd.Timestamp("2027-01-01").value if end_raw is None else TIMESTAMP(end_raw)
        )

        months = (end_ts - start_ts) / (30.4375 * 86400 * 1e9)
        return max(months, 0.0), staff, start_ts

    return (parse_profile_position_staff_months,)


@app.cell
def _(mo, parse_profile_position_staff_months, profiles):
    @mo.persistent_cache
    def get_profile_positions_staff_months():
        return {
            key: list(
                map(
                    parse_profile_position_staff_months,
                    profile.get("fullPositions") or [],
                )
            )
            for key, profile in profiles.items()
        }

    return (get_profile_positions_staff_months,)


@app.cell
def _(get_profile_positions_staff_months):
    profile_position_staff_months = get_profile_positions_staff_months()
    return (profile_position_staff_months,)


@app.cell
def _(np):
    PROFILE_COMPANY_FEATURES = {
        # "profile_tenure_total": lambda v: np.log1p(np.nansum(v[0, :])),
        # "profile_tenure_most_recent": lambda v: (
        #     v[0, 0] if v.shape[-1] else np.nan
        # ),
        # "profile_tenure_longest": lambda v: np.nanmax(v[0], axis=-1),
        # "profile_tenure_mean": lambda v: np.log1p(np.nanmean(v[0], axis=-1)),
        # "profile_tenure_has_n": lambda v: np.count_nonzero(~np.isnan(v[0])),
        "profile_staff_has_n": lambda v: np.log1p(np.count_nonzero(~np.isnan(v[1]))),
        "profile_staff_most_recent": lambda v: v[1, 0] if v.shape[-1] else np.nan,
        # "profile_staff_second_most_recend": lambda v: (
        #     v[1, 0] - v[1, 1] if v.shape[-1] > 1 else np.nan
        # ),
        # "profile_staff_third_most_recend": lambda v: (
        #     v[1, 2] if v.shape[-1] > 2 else np.nan
        # ),
        # "profile_staff_fourth_most_recend": lambda v: (
        #     v[1, 3] if v.shape[-1] > 3 else np.nan
        # ),
        "profile_staff_mean": lambda v: np.nanmean(v[1, :]),
        # "profile_staff_std": lambda v: np.nanstd(v[1, :]),
        # "profile_staff_quantile20": lambda v: np.quantile(
        #     v[1, :], 0.20, axis=-1
        # ),
        # "profile_staff_quantile80": lambda v: np.quantile(
        #     v[1, :], 0.80, axis=-1
        # ),
    }
    return (PROFILE_COMPANY_FEATURES,)


@app.cell
def _(PROFILE_COMPANY_FEATURES, np, pairs, pd, profile_position_staff_months):
    def _():
        cache = {}

        for person in pairs["person"].astype(str).unique():
            positions = profile_position_staff_months.get(person) or []

            ordered = [
                x[:-1]
                for x in sorted(
                    [x for x in positions if np.isfinite(x[2])],
                    key=lambda x: x[2],
                    reverse=True,
                )
            ]

            rows = np.array(ordered, dtype=float).T

            if rows.size == 0 or not rows.shape[-1]:
                cache[person] = {}
                continue

            rows[1] = np.log1p(rows[1])

            staff_months = rows

            feats = {}
            for k, f in PROFILE_COMPANY_FEATURES.items():
                try:
                    feats[k] = f(staff_months)
                except (ValueError, IndexError):
                    feats[k] = np.nan

            cache[person] = feats

        return [cache[str(p)] for p in pairs["person"]]

    profile_company_features = pd.DataFrame(
        _(),
        index=pairs.index,
    )
    return (profile_company_features,)


@app.cell
def _(profile_company_features, train):
    train([profile_company_features])


@app.cell(hide_code=True)
def _(conclude, profile_company_features):
    conclude([profile_company_features], "company size history")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Skills vs. message

    **Hypothesis:** people reply more when the message matches their skills.

    - Compare the **subject** with each skill, weighted by endorsements
    - Keep the best match, and the best and spread among the top 5 skills
    - Add the highest endorsement count
    """)


@app.cell
def _(clean_profile, np):
    def parse_profile_skill(skill) -> tuple[str, int]:
        return clean_profile(skill.get("name") or ""), (
            skill.get("endorsementsCount") or np.nan
        )

    return (parse_profile_skill,)


@app.cell
def _(get_embedding_model, mo, parse_profile_skill, profiles):
    @mo.persistent_cache
    def get_profile_skills_embeddings():
        from itertools import chain
        from collections import defaultdict

        profile_skills = [
            (key, *parse_profile_skill(skill))
            for key, profile in profiles.items()
            for skill in (profile.get("skills") or [])
        ]

        embeddings = get_embedding_model().encode(
            [k for (_, k, _) in profile_skills],
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        result = defaultdict(list)

        for (key, _, end), emb in zip(profile_skills, embeddings):
            result[key].append((emb, end))

        return result

    return (get_profile_skills_embeddings,)


@app.cell
def _(get_profile_skills_embeddings):
    profile_skills_embeddings = get_profile_skills_embeddings()
    return (profile_skills_embeddings,)


@app.cell
def _(np):
    PROFILE_SC_FEATURES = {
        "endorsements": {
            # "sum": np.nansum,
            "max": np.nanmax,
            # "count": lambda v: np.sum(~np.isnan(v)),
            # "quantile_90": lambda v: np.quantile(v, 0.10),
        },
        "skills": {
            "max": lambda v: np.nanmax(v[..., :], axis=-1),
            # "count": lambda v: np.sum(~np.isnan(v)),
            # "most_approved3_max": lambda v: np.nanmax(v[..., :3], axis=-1),
            "most_approved5_max": lambda v: np.nanmax(v[..., :5], axis=-1),
            "most_approved5_std": lambda v: np.nanstd(v[..., :5], axis=-1),
            # "mean": lambda v: np.nanmean(v[..., :], axis=-1),
        },
    }
    return (PROFILE_SC_FEATURES,)


@app.cell
def _(
    PROFILE_SC_FEATURES,
    campaign_step_embeddings,
    np,
    pairs,
    pd,
    profile_skills_embeddings,
):
    def _():
        result = []
        for _, pair in pairs.iterrows():
            person = str(pair["person"])
            campaign = str(pair["campaign"])

            good = [
                x
                for x in profile_skills_embeddings.get(person, [])
                if np.isfinite(x[1])
            ]

            positions = np.array(
                [
                    k
                    for k, _ in sorted(
                        good,
                        key=lambda x: x[1],
                        reverse=True,
                    )
                ]
            )

            endorse = np.log1p(
                np.array(
                    [
                        k
                        for _, k in sorted(
                            good,
                            key=lambda x: x[1],
                            reverse=True,
                        )
                    ]
                )
            )

            first_step = pair["first_step"]

            if pd.isna(first_step):
                result.append({})
                continue

            first_step = int(first_step)

            campaign_vector = campaign_step_embeddings.get(campaign, {}).get(first_step)

            if (
                positions.shape[0] == 0 or positions.shape[-1] == 0
                # or np.all(np.isnan(campaign_vector[1]))
                # or np.any(
                #     np.isnan(positions[1, :])
                # )  # TODO: find where nans come from
            ):
                result.append({})
                continue

            current = {
                f"endorsements_{k}": f(endorse)
                for k, f in PROFILE_SC_FEATURES["endorsements"].items()
            }

            # No subject (e.g. LinkedIn): keep endorsements, skip similarity
            if campaign_vector is not None and np.isfinite(campaign_vector[0]).all():
                similarities = (positions @ campaign_vector.T).T * endorse[:, None].T

                temp = {
                    k: f(similarities[:1]).flatten()
                    for k, f in PROFILE_SC_FEATURES["skills"].items()
                }

                current.update(
                    {
                        f"skills_campaign_sim_{k}_{i}": f[i]
                        for k, f in temp.items()
                        for i in [0]
                    }
                )

            result.append(current)

        return result

    profile_sc_features = pd.DataFrame(
        _(),
        index=pairs.index,
    )
    return (profile_sc_features,)


@app.cell
def _(profile_sc_features, train):
    train([profile_sc_features])


@app.cell(hide_code=True)
def _(conclude, profile_sc_features):
    conclude([profile_sc_features], "skill match and endorsements")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Career variety

    **Hypothesis:** people with varied careers reply differently from specialists.

    - Look at the industries of the 5 latest positions
    - Average distance between them
    - Smallest distance between any two
    - How evenly the similarities are spread
    """)


@app.cell
def _(np):
    def _pairwise_vector(sim):
        """Accept a 1-D similarity vector or a 2-D full similarity matrix."""
        sim = np.asarray(sim, dtype=float)
        if sim.ndim == 2:
            iu = np.triu_indices_from(sim, k=1)
            sim = sim[iu]
        sim = sim.ravel()
        return sim[np.isfinite(sim)]

    def _ild_mean(sim):
        """ILAD: 1 - mean pairwise similarity. Higher = more diverse."""
        s = _pairwise_vector(sim)
        return float(1.0 - s.mean()) if s.size else np.nan

    def _ild_min(sim):
        """ILMD / worst-case: 1 - max pairwise similarity. Higher = better worst case."""
        s = _pairwise_vector(sim)
        return float(1.0 - s.max()) if s.size else np.nan

    def _sim_std(sim):
        s = _pairwise_vector(sim)
        return float(s.std(ddof=0)) if s.size else np.nan

    def _near_duplicate_rate(sim, threshold=0.95):
        s = _pairwise_vector(sim)
        return float((s >= threshold).mean()) if s.size else np.nan

    def _sim_entropy(sim):
        """Entropy of normalized pairwise similarities. NaN-safe."""
        s = _pairwise_vector(sim)
        if s.size == 0:
            return np.nan
        x = s - s.min()  # shift to non-negative
        total = x.sum()
        if total <= 1e-12:
            return 0.0
        p = x / total
        p = p[p > 0]
        return float(-np.sum(p * np.log(p)))

    def _graph_entropy(sim):
        """
        Graph entropy over a full similarity matrix.
        Mean per-node entropy, NOT sum, so profiles of different sizes are comparable.
        """
        K = np.asarray(sim, dtype=float)
        if K.ndim != 2 or K.shape[0] < 2:
            return np.nan

        D = 1.0 - K
        np.fill_diagonal(D, 0.0)
        D[~np.isfinite(D)] = 0.0

        row_sum = D.sum(axis=1, keepdims=True)
        row_sum[row_sum <= 1e-12] = 1.0
        P = D / row_sum

        with np.errstate(divide="ignore", invalid="ignore"):
            H = -np.nansum(P * np.log(P), axis=1)

        return float(H.mean())

    def _effective_rank(sim):
        """Entropy effective rank of a PSD kernel/similarity matrix."""
        K = np.asarray(sim, dtype=float)
        if K.ndim != 2 or K.shape[0] < 2:
            return np.nan

        w = np.linalg.eigvalsh(K)
        w = np.clip(w, 0.0, None)
        total = w.sum()
        if total <= 1e-12:
            return np.nan

        p = w / total
        p = p[p > 0]
        return float(np.exp(-np.sum(p * np.log(p))))

    def _logdet_diversity(sim, eps=1e-6):
        """DPP/log-determinant diversity. Larger = more spread out."""
        K = np.asarray(sim, dtype=float)
        if K.ndim != 2 or K.shape[0] < 2:
            return np.nan

        sign, logdet = np.linalg.slogdet(K + eps * np.eye(K.shape[0]))
        return float(logdet) if sign > 0 else np.nan

    def _diversity(v):
        """
        Drop-in replacement for the current centroid-alignment function.
        This is standard ILAD/ILD mean diversity.
        """
        return _ild_mean(v)

    # v is (n_positions, dim), so v[:5] @ v[:5].T is the similarity matrix
    PROFILE_DIV_FEATURES = {
        "positions": {
            "profile_positions_diversity": lambda v: _ild_mean(v[:5] @ v[:5].T),
            "profile_positions_diversity_min": lambda v: _ild_min(v[:5] @ v[:5].T),
            # "profile_positions_near_duplicate_rate": lambda v: (
            #     _near_duplicate_rate(v[..., :5])
            # ),
            # "profile_positions_sim_std": lambda v: _sim_std(v[..., :5]),
            "profile_positions_sim_entropy": lambda v: _sim_entropy(v[:5] @ v[:5].T),
        },
        "positions_trend": {
            "profile_positions_adjacent_sim_latest": (
                lambda v: v[0] if len(v) else np.nan
            ),
            # "profile_positions_diversity_latest_3": (
            #     lambda v: _ild_mean(v[:2]) if len(v) >= 2 else np.nan
            # ),
            # "profile_positions_diversity_latest_5": (
            #     lambda v: _ild_mean(v[:4]) if len(v) >= 4 else np.nan
            # ),
            # "profile_positions_diversity_latest_10": (
            #     lambda v: _ild_mean(v[:9]) if len(v) >= 9 else np.nan
            # ),
            # "profile_positions_diversity_min_latest_5": (
            #     lambda v: _ild_min(v[:4]) if len(v) >= 4 else np.nan
            # ),
        },
    }
    return (PROFILE_DIV_FEATURES,)


@app.cell
def _(PROFILE_DIV_FEATURES, np, pairs, pd, profile_positions_embeddings):
    def _():
        result = []

        for person in pairs["person"].astype(str):
            person_positions = profile_positions_embeddings.get(person)

            if not person_positions:
                result.append({})
                continue

            person_positions = [x for x in person_positions if np.isfinite(x[3])]

            person_positions.sort(
                key=lambda x: x[3],
                reverse=True,
            )

            if not person_positions:
                result.append({})
                continue

            positions = np.stack(
                [np.asarray([x[i] for x in person_positions]) for i in [0, 1]]
            )

            # Normalize concatenated embeddings
            # norms = np.linalg.norm(positions, axis=1, keepdims=True)
            # positions = positions / np.maximum(norms, 1e-12)

            # Similarity between consecutive positions (newest first)
            similarities = np.stack(
                [
                    np.sum(positions[i, :-1] * positions[i, 1:], axis=-1)
                    if len(positions) > 1
                    else np.array([], dtype=float)
                    for i in [0, 1]
                ]
            )

            features = {}
            # print(positions.shape)
            for k, f in PROFILE_DIV_FEATURES["positions"].items():
                for i in [0]:
                    # print(positions[i, ...].shape)
                    features[f"{k}_{i}"] = f(positions[i, ...])

            # for k, f in PROFILE_DIV_FEATURES["positions_trend"].items():
            #     for i in [1]:
            #         features[f"{k}_{i}"] = f(similarities[i])

            result.append(features)

        return result

    profile_diversity_features = pd.DataFrame(
        _(),
        index=pairs.index,
    )
    return (profile_diversity_features,)


@app.cell
def _(profile_diversity_features, train):
    train([profile_diversity_features])


@app.cell(hide_code=True)
def _(conclude, profile_diversity_features):
    conclude([profile_diversity_features], "industry variety of the career")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### All profile features together

    **Question:** do weak signals add up when combined?
    """)


@app.cell
def _(
    profile_company_features,
    profile_diversity_features,
    profile_pc_features,
    profile_sc_features,
    train,
):
    train(
        [
            profile_diversity_features,
            profile_pc_features,
            profile_sc_features,
            profile_company_features,
        ]
    )


@app.cell(hide_code=True)
def _(
    conclude,
    profile_company_features,
    profile_diversity_features,
    profile_pc_features,
    profile_sc_features,
):
    conclude(
        [
            profile_diversity_features,
            profile_pc_features,
            profile_sc_features,
            profile_company_features,
        ],
        "all four profile groups",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Post features

    - **Question:** do recent posts say who will reply?
    - **Safe in time:** only posts published before the first message
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Latest post vs. message

    **Hypothesis:** people reply more when the message matches what they post about.

    - Compare the email **subject** with every post
    - Ask where the **newest** post ranks among the person's posts
    - Messages with no subject get no value
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Posts embeddings
    """)


@app.cell
def _(get_embedding_model, mo, np, posts):
    @mo.persistent_cache
    def get_posts_with_embeddings():

        content_type_embeddings = get_embedding_model().encode(
            posts["content_type"].fillna("").tolist(),
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        text_embeddings = get_embedding_model().encode(
            posts["text"].tolist(),
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        # Do not treat empty text as semantic information.
        text_embeddings = np.asarray(text_embeddings, dtype=np.float32).copy()
        text_embeddings[(posts["text"].str.strip() == "").to_numpy()] = np.nan

        result = posts.copy()

        result["content_type_emb"] = list(content_type_embeddings)
        result["text_emb"] = list(text_embeddings)

        return result

    return (get_posts_with_embeddings,)


@app.cell
def _(get_posts_with_embeddings):
    posts_emb = get_posts_with_embeddings()
    return (posts_emb,)


@app.cell
def _(campaign_step_embeddings, mo, np, pairs, pd, posts_emb):
    @mo.persistent_cache
    def get_pairs_post_sim():
        _pairs_sim = pairs.copy()
        _pairs_sim["similarities"] = None
        for idx, pair in _pairs_sim.iterrows():
            person = str(pair["person"])
            campaign = str(pair["campaign"])

            first_step = pair["first_step"]

            if pd.isna(first_step):
                continue

            first_step = int(first_step)

            campaign_vector = campaign_step_embeddings.get(campaign, {}).get(first_step)
            person_posts = posts_emb[
                posts_emb["author"].astype(str) == person
            ].sort_values("posted_at")

            if len(person_posts) == 0 or campaign_vector is None:
                _pairs_sim.at[idx, "similarities"] = None
                continue

            # post_embeddings = np.stack(
            #     [
            #         np.stack([ct, tx])
            #         for ct, tx in zip(
            #             person_posts["content_type_emb"],
            #             person_posts["text_emb"],
            #         )
            #     ]
            # )
            post_embeddings = np.stack(person_posts["text_emb"])

            similarities = (post_embeddings @ campaign_vector.T).T
            _pairs_sim.at[idx, "similarities"] = similarities
        return _pairs_sim

    return (get_pairs_post_sim,)


@app.cell
def _(get_pairs_post_sim):
    pairs_sim = get_pairs_post_sim()
    return (pairs_sim,)


@app.cell
def _(np):
    def rank_desc(v):
        """(..., m) similarities → (..., m) 0-based ranks, 0 = most similar.
        NaNs sort last (treated as worst)."""
        v = np.nan_to_num(np.asarray(v, dtype=float), nan=-np.inf)
        return np.argsort(np.argsort(-v, axis=-1, kind="stable"), axis=-1)

    def rank_percentile(v):
        """(..., m) → (..., m): 1.0 for the top candidate, 1/m for the bottom."""
        r = rank_desc(v)
        return (v.shape[-1] - r) / v.shape[-1]

    def dcg_discount(v):
        """(..., m): 1/log2(rank + 2) — the DCG discount at the candidate's rank."""
        return 1.0 / np.log2(rank_desc(v) + 2)

    def ndcg_scalar(rels, k=None):
        """rels: (..., m) graded relevance, ALREADY IN RANKED ORDER → (...,)."""
        rels = np.asarray(rels, dtype=float)
        if k is not None:
            rels = rels[..., :k]
        m = rels.shape[-1]
        disc = 1.0 / np.log2(np.arange(2, m + 2))
        dcg = np.sum((2.0**rels - 1.0) * disc, axis=-1)
        ideal = np.sort(rels, axis=-1)[..., ::-1]
        idcg = np.sum((2.0**ideal - 1.0) * disc, axis=-1)
        return np.where(idcg > 0, dcg / idcg, 0.0)

    # ───────────────────────── feature registry ─────────────────────────

    POSTS_CAMPAIGN_FEATURES = {
        "rank_desc": lambda v: rank_desc(v),
        "rank_percentile": lambda v: rank_percentile(v),
        "dcg_discount": lambda v: dcg_discount(v),
        "ndcg_broadcast": lambda rels: np.broadcast_to(
            ndcg_scalar(rels)[..., None], rels.shape
        ),
    }
    return (POSTS_CAMPAIGN_FEATURES,)


@app.cell
def _(POSTS_CAMPAIGN_FEATURES, np, pairs_sim, pd):
    def _():
        result = []
        for _, row in pairs_sim.iterrows():
            similarities = row["similarities"]

            CHOSEN = {}

            if similarities is None:
                result.append({})
                continue

            # Subject row only, newest post first, posts without text dropped
            similarities = similarities[:1, ::-1]
            similarities = similarities[:, np.isfinite(similarities[0])]

            if similarities.shape[-1] == 0:
                result.append({})
                continue

            current = {
                k: f(similarities).flatten()
                # k: print(similarities.shape)
                for k, f in POSTS_CAMPAIGN_FEATURES.items()
            }

            result.append(
                {
                    f"{k}_{i}": c[i]
                    for k, c in current.items()
                    for i in [0]
                    # if f"{k}_{i}" in CHOSEN
                }
            )

        return result

    posts_campaign_features = pd.DataFrame(
        _(),
        index=pairs_sim.index,
    )
    return (posts_campaign_features,)


@app.cell
def _(posts_campaign_features, train):
    train([posts_campaign_features])


@app.cell(hide_code=True)
def _(conclude, posts_campaign_features):
    conclude(
        [posts_campaign_features],
        "rank of the newest post by similarity to the subject",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Post variety

    **Hypothesis:** people who post on many topics reply differently from focused ones.

    - Each post = its format + its text
    - Variety of the 5 latest posts
    - Similarity between the two newest posts
    """)


@app.cell
def _(mo, np, pairs, posts_emb):
    @mo.persistent_cache
    def get_pairs_post_diversity():
        _pairs_div = pairs.copy()
        _pairs_div["post_positions"] = None
        _pairs_div["content_types"] = None

        for idx, pair in _pairs_div.iterrows():
            person = str(pair["person"])

            person_posts = posts_emb[
                posts_emb["author"].astype(str) == person
            ].sort_values("posted_at")

            if len(person_posts) == 0:
                _pairs_div.at[idx, "post_positions"] = None
                _pairs_div.at[idx, "content_types"] = None
                continue

            post_positions = np.array(
                [
                    np.concatenate([ct, tx])
                    for ct, tx in zip(
                        person_posts["content_type_emb"],
                        person_posts["text_emb"],
                    )
                ]
            ).T

            content_types = np.array([person_posts["content_type_emb"].tolist()])

            _pairs_div.at[idx, "post_positions"] = post_positions
            _pairs_div.at[idx, "content_types"] = content_types

        return _pairs_div

    return (get_pairs_post_diversity,)


@app.cell
def _(get_pairs_post_diversity):
    pairs_div = get_pairs_post_diversity()
    return (pairs_div,)


@app.cell
def _(np):
    def _pairwise_vector(sim):
        """Accept a 1-D similarity vector or a 2-D full similarity matrix."""
        sim = np.asarray(sim, dtype=float)
        if sim.ndim == 2:
            iu = np.triu_indices_from(sim, k=1)
            sim = sim[iu]
        sim = sim.ravel()
        return sim[np.isfinite(sim)]

    def _ild_mean(sim):
        """ILAD: 1 - mean pairwise similarity. Higher = more diverse."""
        s = _pairwise_vector(sim)
        return float(1.0 - s.mean()) if s.size else np.nan

    def _ild_min(sim):
        """ILMD / worst-case: 1 - max pairwise similarity. Higher = better worst case."""
        s = _pairwise_vector(sim)
        return float(1.0 - s.max()) if s.size else np.nan

    def _sim_std(sim):
        s = _pairwise_vector(sim)
        return float(s.std(ddof=0)) if s.size else np.nan

    def _near_duplicate_rate(sim, threshold=0.95):
        s = _pairwise_vector(sim)
        return float((s >= threshold).mean()) if s.size else np.nan

    def _sim_entropy(sim):
        """Entropy of normalized pairwise similarities. NaN-safe."""
        s = _pairwise_vector(sim)
        if s.size == 0:
            return np.nan
        x = s - s.min()  # shift to non-negative
        total = x.sum()
        if total <= 1e-12:
            return 0.0
        p = x / total
        p = p[p > 0]
        return float(-np.sum(p * np.log(p)))

    def _graph_entropy(sim):
        """
        Graph entropy over a full similarity matrix.
        Mean per-node entropy, NOT sum, so profiles of different sizes are comparable.
        """
        K = np.asarray(sim, dtype=float)
        if K.ndim != 2 or K.shape[0] < 2:
            return np.nan

        D = 1.0 - K
        np.fill_diagonal(D, 0.0)
        D[~np.isfinite(D)] = 0.0

        row_sum = D.sum(axis=1, keepdims=True)
        row_sum[row_sum <= 1e-12] = 1.0
        P = D / row_sum

        with np.errstate(divide="ignore", invalid="ignore"):
            H = -np.nansum(P * np.log(P), axis=1)

        return float(H.mean())

    def _effective_rank(sim):
        """Entropy effective rank of a PSD kernel/similarity matrix."""
        K = np.asarray(sim, dtype=float)
        if K.ndim != 2 or K.shape[0] < 2:
            return np.nan

        w = np.linalg.eigvalsh(K)
        w = np.clip(w, 0.0, None)
        total = w.sum()
        if total <= 1e-12:
            return np.nan

        p = w / total
        p = p[p > 0]
        return float(np.exp(-np.sum(p * np.log(p))))

    def _logdet_diversity(sim, eps=1e-6):
        """DPP/log-determinant diversity. Larger = more spread out."""
        K = np.asarray(sim, dtype=float)
        if K.ndim != 2 or K.shape[0] < 2:
            return np.nan

        sign, logdet = np.linalg.slogdet(K + eps * np.eye(K.shape[0]))
        return float(logdet) if sign > 0 else np.nan

    def _diversity(v):
        """
        Drop-in replacement for the current centroid-alignment function.
        This is standard ILAD/ILD mean diversity.
        """
        return _ild_mean(v)

    # v is (n_posts, dim), so v[:5] @ v[:5].T is the similarity matrix
    POSTS_DIV_FEATURES = {
        "posts": {
            "profile_posts_diversity": lambda v: _ild_mean(v[:5] @ v[:5].T),
            "profile_posts_diversity_min": lambda v: _ild_min(v[:5] @ v[:5].T),
            # "profile_positions_near_duplicate_rate": lambda v: (
            #     _near_duplicate_rate(v[..., :5])
            # ),
            # "profile_positions_sim_std": lambda v: _sim_std(v[..., :5]),
            "profile_posts_sim_entropy": lambda v: _sim_entropy(v[:5] @ v[:5].T),
        },
        "posts_trend": {
            "profile_posts_adjacent_sim_latest": (lambda v: v[0] if len(v) else np.nan),
            # "profile_positions_diversity_latest_3": (
            #     lambda v: _ild_mean(v[:2]) if len(v) >= 2 else np.nan
            # ),
            # "profile_positions_diversity_latest_5": (
            #     lambda v: _ild_mean(v[:4]) if len(v) >= 4 else np.nan
            # ),
            # "profile_positions_diversity_latest_10": (
            #     lambda v: _ild_mean(v[:9]) if len(v) >= 9 else np.nan
            # ),
            # "profile_positions_diversity_min_latest_5": (
            #     lambda v: _ild_min(v[:4]) if len(v) >= 4 else np.nan
            # ),
        },
    }
    return (POSTS_DIV_FEATURES,)


@app.cell
def _(POSTS_DIV_FEATURES, np, pairs_div, pd):
    def _():
        result = []
        for _, row in pairs_div.iterrows():
            post_positions = row["post_positions"]
            content_types = row["content_types"]

            if post_positions is None:
                result.append({})
                continue
            else:
                # (n_posts, dim), newest first; two unit parts -> divide by √2
                post_positions = post_positions.T[::-1] / np.sqrt(2)

            similarities = (
                np.sum(post_positions[1:] * post_positions[:-1], axis=1)
                if len(post_positions) > 1
                else np.array([np.nan])
            )

            result.append(
                {
                    **{
                        k: f(post_positions)
                        for k, f in POSTS_DIV_FEATURES["posts"].items()
                    },
                    **{
                        k: f(similarities)
                        for k, f in POSTS_DIV_FEATURES["posts_trend"].items()
                    },
                    # **{
                    #     k: f(content_types)
                    #     for k, f in POSTS_DIV_FEATURES["content_type"].items()
                    # },
                }
            )

        return result

    posts_diversity_features = pd.DataFrame(
        _(),
        index=pairs_div.index,
    )
    return (posts_diversity_features,)


@app.cell
def _(posts_diversity_features, train):
    train([posts_diversity_features])


@app.cell(hide_code=True)
def _(conclude, posts_diversity_features):
    conclude([posts_diversity_features], "variety of the latest posts")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Person's authority

    **Hypothesis:** decision makers and regular employees reply differently.

    - Read the profile headline, or the lead title if there is none
    - Compare it with descriptions of high and low authority
    - Five views: decision, budget, function, team, strategy
    """)


@app.cell
def _(get_embedding_model, mo, np, profiles):
    @mo.persistent_cache
    def get_profile_headline_embeddings():
        import re

        author_keys = list(profiles.keys())

        headlines = [
            re.sub(r"⟨.*?⟩", "", str(profile.get("headline") or "")).strip()
            for profile in profiles.values()
        ]

        model = get_embedding_model()

        embeddings = model.encode(
            headlines,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        ).copy()

        missing = np.array([not headline for headline in headlines])

        embeddings[missing] = np.nan

        return dict(zip(author_keys, embeddings))

    return (get_profile_headline_embeddings,)


@app.cell
def _(get_profile_headline_embeddings):
    profile_headline_embeddings = get_profile_headline_embeddings()
    return (profile_headline_embeddings,)


@app.cell
def _(get_embedding_model, mo, np):
    AUTHORITY_REFERENCES = {
        "decision": (
            "Chief executive or senior executive with final decision-making authority, "
            "responsible for approving business decisions.",
            "Individual contributor with no decision-making authority, "
            "who follows decisions made by others.",
        ),
        "budget": (
            "Budget owner with authority to allocate resources, approve expenditure "
            "and control departmental spending.",
            "Employee with no budget ownership or spending approval authority.",
        ),
        "functional": (
            "Head of department or functional director responsible for a business "
            "function and its outcomes.",
            "Junior employee or specialist who performs tasks within a function "
            "without owning the function.",
        ),
        "supervisory": (
            "People manager responsible for leading a team, managing employees "
            "and assigning work.",
            "Individual contributor who does not manage or supervise employees.",
        ),
        "strategic": (
            "Senior leader responsible for defining business strategy, setting "
            "organizational priorities and long-term direction.",
            "Operational employee responsible for executing an established strategy.",
        ),
    }

    @mo.persistent_cache
    def get_authority_reference_embeddings():
        model = get_embedding_model()

        names = list(AUTHORITY_REFERENCES)
        texts = [text for pair in AUTHORITY_REFERENCES.values() for text in pair]

        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        return {name: embeddings[i * 2 : i * 2 + 2] for i, name in enumerate(names)}

    return (get_authority_reference_embeddings,)


@app.cell
def _(get_embedding_model, mo, np, pairs):
    @mo.persistent_cache
    def get_lead_title_embeddings():
        titles = pairs["lead_title"].dropna().astype(str).str.strip()

        titles = titles[titles.ne("")].unique().tolist()

        model = get_embedding_model()

        embeddings = model.encode(
            titles,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        return dict(zip(titles, embeddings))

    return (get_lead_title_embeddings,)


@app.cell
def _(
    get_authority_reference_embeddings,
    get_lead_title_embeddings,
    np,
    pairs,
    pd,
    profile_headline_embeddings,
):
    def _():
        reference_embeddings = get_authority_reference_embeddings()
        lead_title_embeddings = get_lead_title_embeddings()
        result = []

        for _, pair in pairs.iterrows():
            person = str(pair["person"])

            lead_title = str(pair["lead_title"]).strip()
            headline = profile_headline_embeddings.get(person)

            # No profile or empty headline: fall back to the lead title
            if headline is None or not np.all(np.isfinite(headline)):
                headline = lead_title_embeddings.get(lead_title)

            if headline is None:
                result.append({})
                continue

            current = {}

            for name, references in reference_embeddings.items():
                similarities = headline @ references.T

                current[f"authority_{name}_high_similarity"] = similarities[0]
                current[f"authority_{name}_authority_margin"] = (
                    similarities[0] - similarities[1]
                )

            result.append(current)

        return result

    profile_authority_features = pd.DataFrame(
        _(),
        index=pairs.index,
    )
    return (profile_authority_features,)


@app.cell
def _(profile_authority_features, train):
    train([profile_authority_features])


@app.cell(hide_code=True)
def _(conclude, profile_authority_features):
    conclude([profile_authority_features], "authority read from the headline")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Final evaluation

    - All feature groups together against the baseline
    - **Test** is the number to report
    """)


@app.cell
def _(
    posts_campaign_features,
    posts_diversity_features,
    profile_authority_features,
    profile_company_features,
    profile_diversity_features,
    profile_pc_features,
    profile_sc_features,
    train,
):
    train(
        [
            profile_diversity_features,
            profile_pc_features,
            profile_sc_features,
            profile_company_features,
            posts_diversity_features,
            posts_campaign_features,
            profile_authority_features,
        ]
    )


@app.cell(hide_code=True)
def _(
    conclude,
    posts_campaign_features,
    posts_diversity_features,
    profile_authority_features,
    profile_company_features,
    profile_diversity_features,
    profile_pc_features,
    profile_sc_features,
):
    conclude(
        [
            profile_diversity_features,
            profile_pc_features,
            profile_sc_features,
            profile_company_features,
            posts_diversity_features,
            posts_campaign_features,
            profile_authority_features,
        ],
        "every feature group at once",
        parts=("val", "test"),
    )


if __name__ == "__main__":
    app.run()



