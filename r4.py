"""R4. Gradient boosting, profile embeddings and within-campaign corrections."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from baseline import SETTINGS
from kairos_outreach.data import DATA_DIR

OUT = Path("results/round3")
VECTORS = {"text": "profile/embeddings", "skills": "profile/skills"}
CELLS = {"full": ["mask", "email", "channel", "step"], "route": ["channel", "step"], "title": ["title"]}


def clean(text):
    # Shared anonymisation tags should not create a match.
    return re.sub(r"⟨[^⟩]*⟩", " ", text or "").strip()


CAT = dict(iterations=160, learning_rate=0.05, depth=5, l2_leaf_reg=4,
           random_seed=42, thread_count=4, verbose=False, allow_writing_files=False)


ROLES = {
    "executive": r"ceo|cfo|cmo|coo|cto|chief|president|vp",
    "owner": r"founder|owner|partner|entrepreneur",
    "marketing": r"marketing|brand|growth|communication[s]?|media|advertising|content",
    "sales": r"sales|business development|commercial|revenue|account",
    "tech": r"tech|technology|engineering|engineer|software|data|developer|it",
    "talent": r"hr|people|human resources|talent|recruiter",
    "product": r"product|design|designer|ux",
    "advisory": r"consultant|consulting|advisor|strategy",
}


def role_flags(values, prefix):
    title = values.fillna("").map(clean).str.casefold()
    return pd.DataFrame({f"{prefix}_{k}": title.str.contains(r"\b(?:" + pat + r")\b")
                         for k, pat in ROLES.items()}, dtype=float)


def blend(x, data, fit, hold):
    models = [HistGradientBoostingClassifier(**SETTINGS),
              HistGradientBoostingClassifier(**dict(SETTINGS, max_iter=80, early_stopping=False)),
              CatBoostClassifier(loss_function="Logloss", **CAT)]
    return np.mean([model.fit(x.iloc[fit], data.label.iloc[fit]).predict_proba(x.iloc[hold])[:, 1]
                    for model in models], axis=0)


def vector_rows(path, people):
    with np.load(path, allow_pickle=False) as archive:
        ids = pd.Index(archive["person"])
        v = archive["vectors"]
    if not ids.is_unique or len(ids) != len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid encoder cache")
    idx = ids.get_indexer(people)
    valid = idx >= 0
    x = np.zeros((len(idx), v.shape[1]), dtype=np.float32)
    x[valid] = v[idx[valid]]
    return x, valid


def correction(x, valid, labels, fit, hold, strength=1.):
    """Fit on covered training rows only. Uncovered scores receive zero correction."""
    train = fit[valid[fit]]
    result = np.zeros(len(hold))
    use = valid[hold]
    if not use.any() or len(np.unique(labels[train])) < 2:
        return result
    model = LogisticRegression(C=strength, max_iter=500).fit(x[train], labels[train])
    mean = model.decision_function(x[train]).mean()
    result[use] = model.decision_function(x[hold[use]]) - mean
    return result


def semantic_scores(table, fit, hold, base, split):
    shift = np.zeros(len(hold))
    for file in ("embeddings.npz", "skills.npz"):
        x, valid = vector_rows(OUT / "profile" / file, table.person)
        if split == "test":
            x[hold], valid[hold] = vector_rows(OUT / "profile_test" / file, table.person.iloc[hold])
        if not valid[fit].any() or not valid[hold].any():
            raise ValueError(f"Check {file} coverage for train and {split}")
        shift += 0.25 * correction(x, valid, table.label.to_numpy(), fit, hold, 4.)
    scores = base.copy()
    use = shift != 0
    scores[use] = expit(logit(scores[use].clip(1e-10, 1-1e-10)) + shift[use])
    return scores


def _endorsements(profile):
    skills = profile.get("skills") or []
    counts = [s["endorsementsCount"] for s in skills
              if isinstance(s, dict) and s.get("endorsementsCount") is not None]
    total = sum(counts) if counts else np.nan
    followers = profile.get("followers")
    return {
        "endorse_observed": len(counts) if profile.get("skills") is not None else np.nan,
        "endorse_sum": total,
        "endorse_max": max(counts, default=np.nan),
        "endorse_share": sum(c > 0 for c in counts) / len(skills) if skills else np.nan,
        "endorse_concentration": sum((c / total) ** 2 for c in counts) if total > 0 else np.nan,
        "endorse_per_follower": total / (1 + followers) if followers is not None else np.nan,
    }


def professional_features(people, data_dir):
    """Keep row order and schema even when all requested profiles are missing."""
    root = Path(data_dir)
    index = pd.Index(people, name="person").unique()
    rows = []
    for person in index:
        path = root / "authors" / f"{person}.json"
        rows.append(_endorsements(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else {})
    return pd.DataFrame(rows, index=index, columns=list(_endorsements({})), dtype=float)


def loss_grad(beta, x, group, y, penalty):
    """Negative log softmax per reply over recipients of the same campaign."""
    z = x @ beta
    maxima = np.full(group.max() + 1, -np.inf)
    np.maximum.at(maxima, group, z)
    offset = z - maxima[group]
    sums = np.bincount(group, weights=np.exp(offset))
    log_p = offset - np.log(sums[group])
    n_positive = np.bincount(group, weights=y)
    grad = x.T @ (np.exp(log_p) * n_positive[group] - y)
    return -y @ log_p + .5 * penalty * (beta @ beta), grad + penalty * beta


def rank(x, campaigns, labels, fit, hold, penalty):
    group = pd.factorize(campaigns.iloc[fit])[0]
    result = minimize(loss_grad, np.zeros(x.shape[1]),
                      args=(x[fit], group, labels.to_numpy()[fit], penalty),
                      jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    return x[hold] @ result.x


def normalized(frame, fit):
    # Median imputation, percentile clipping and standardization use fit statistics only.
    lower, upper = frame.iloc[fit].quantile(.01), frame.iloc[fit].quantile(.99)
    trimmed = frame.clip(lower=lower, upper=upper, axis=1)
    x = trimmed.fillna(trimmed.iloc[fit].median()).fillna(0.)
    mean = x.iloc[fit].mean()
    sigma = x.iloc[fit].std().replace(0, 1)
    return sparse.csr_matrix(((x-mean)/sigma).clip(-4, 4).to_numpy())


def groups(raw):
    """Use only the list fields of the current contact. An absent value is a category."""
    t = raw.lead_title.str.strip()
    m = (4 * t.ne("").astype(int) + 2 * raw.lead_country.str.strip().ne("").astype(int)
         + raw.lead_industry.str.strip().ne("").astype(int))
    return pd.DataFrame({
        "campaign": raw.campaign,
        "mask": m,
        "email": raw.lead_email,
        "channel": raw.first_channel,
        "step": raw.first_step,
        "title": t.map(clean).str.casefold().str.strip(),
    }).reset_index(drop=True)


def delta(g, labels, fit, hold, key, k, scope="campaign"):
    """Shrink the training cell rate to its campaign rate. Return an additive log-odds shift."""
    train = g.iloc[fit].assign(y=np.asarray(labels)[fit])
    target = g.iloc[hold]
    if train.y.isna().any():
        raise ValueError("Missing training labels")
    prior = (train.y.sum() + 1) / (len(train) + 50)
    rates = train.groupby("campaign").y.agg(["sum", "size"])
    rates = (rates["sum"] + 1) / (rates["size"] + 50)
    mu = target.campaign.map(rates).fillna(prior).to_numpy()
    keys = (["campaign"] if scope == "campaign" else []) + CELLS[key]
    counts = train.groupby(keys, sort=False).y.agg(["sum", "size"])
    lookup = target[keys].join(counts, on=keys, validate="m:1")
    n = lookup["size"].fillna(0).to_numpy()
    y = lookup["sum"].fillna(0).to_numpy()
    return np.where(n > 0, logit((y + k * mu) / (n + k)) - logit(mu), 0.)


def endorsements(data):
    return professional_features(data.person.unique(), DATA_DIR).loc[data.person].reset_index(drop=True)


def cohort_parts(data, g, professional, fit, hold):
    labels = data.label
    return [delta(g, labels, fit, hold, "full", 100.),
            0.5 * delta(g, labels, fit, hold, "route", 25.),
            0.5 * delta(g, labels, fit, hold, "title", 25., "shared"),
            rank(normalized(professional, fit), data.campaign, labels, fit, hold, 40.)]


def cohort_scores(data, fit, hold, base):
    parts = cohort_parts(data, groups(data), endorsements(data), fit, hold)
    return expit(logit(base) + sum(parts))
