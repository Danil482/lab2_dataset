import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import OneHotEncoder


def scale_numeric(features, train):
    values = features.copy()
    for name in values:
        if name not in ("followers", "reactions", "conversation") and values.loc[train, name].max() > 1:
            values[name] = np.log1p(values[name].clip(lower=0))
    fit = values.loc[train]
    z = (values - fit.mean()) / fit.std().clip(lower=0.35)
    return z.fillna(0).clip(-3, 3).to_numpy()


def local_terms(values, group):
    matrix = sparse.coo_matrix(values)
    rows, width = matrix.shape
    columns = matrix.col + group[matrix.row] * width
    size = width * (int(group.max()) + 1)
    return sparse.csr_matrix((matrix.data, (matrix.row, columns)), shape=(rows, size))


def rank_flags(features, stats):
    history = features.history
    plans = features.plans
    basic = features.leads[[
        "title", "country", "industry", "has_profile", "dm", "invite", "corp", "free", "in_kairos"
    ]]
    extra = pd.DataFrame({
        "solo": history.exposure == 1,
        "few": history.exposure <= 3,
        "many": history.exposure > 10,
        "new_invite": history.other_invite > 0,
        "new_dm": history.other_dm > 0,
        "many_dm": history.other_dm > 1,
        "other_fields": history.other_industry > 0,
        "other_jobs": history.other_title > 0,
        "job_lost": history.title_lost,
        "job_once": history.only_title,
        "social_once": history.only_social,
        "near": stats.nearby > 0,
        "gap": stats.out_skipped > .85,
        "mutual_gap": stats.jac_skipped > .7,
        "outlier": stats.jac_nearest < .1,
        "switch": plans.switch,
        "dm_corp": plans.dm_corp,
        "invite_corp": plans.invite_corp,
        "unknown": plans.direct_mail_unknown,
        "personal": plans.greeting,
        "active": features.profiles.original > 0,
        "low": features.profiles.followers < 6,
    })
    return pd.concat([basic, extra.astype(float)], axis=1).to_numpy(dtype=float)


def rank_matrix(pairs, features, graph, fit):
    leads = features.leads
    categories = pairs[["lead_industry", "lead_country", "lead_title"]].copy()
    categories["segment"] = (
        leads.fields * 32 + leads.has_profile * 16 + leads.dm * 8
        + leads.invite * 4 + leads.corp * 2 + leads.free
    )
    encoder = OneHotEncoder(min_frequency=15, handle_unknown="ignore")
    encoder.fit(categories.loc[fit])

    numeric = pd.concat([
        features.profiles,
        leads[["executive", "title_length", "manager", "first_step"]],
        features.history[["exposure", "other_title", "other_social", "other_dm", "other_industry"]],
        graph.stats[[
            "jac_nearest", "jac_skipped", "jac_lost", "novelty", "out_skipped",
            "title_changed", "rare_edges", "far", "nearby", "dm_changed"
        ]],
    ], axis=1)
    flags = rank_flags(features, graph.stats)
    local = np.column_stack([flags, graph.membership])
    blocks = [
        flags * 1.5,
        scale_numeric(numeric, fit) * .5,
        encoder.transform(categories),
        graph.membership,
        local_terms(local, graph.campaign),
        local_terms(local, graph.cluster),
    ]
    return sparse.hstack(blocks, format="csr", dtype=float)


def comparisons(train):
    winners, losers, weights = [], [], []
    for _, group in train.reset_index(drop=True).groupby("campaign"):
        yes = group.index[group["label"] == 1].to_numpy()
        no = group.index[group["label"] == 0].to_numpy()
        if len(yes) and len(no):
            winners.append(np.repeat(yes, len(no)))
            losers.append(np.tile(no, len(yes)))
            weights.append(np.full(len(yes) * len(no), 1 / np.sqrt(len(no))))
    weight = np.concatenate(weights)
    weight *= train["label"].sum() / weight.sum()
    return np.concatenate(winners), np.concatenate(losers), weight


def optimize(objective, size):
    result = minimize(
        objective, np.zeros(size), method="L-BFGS-B", jac=True,
        options={"maxiter": 150, "ftol": 1e-7},
    )
    if result.status == 1:
        print("L-BFGS reached its iteration limit, using the last iterate.")
    elif not result.success:
        raise RuntimeError(result.message)
    return result.x


def fit_pairwise(design, train, penalty, offset=0.0):
    win, loss, weight = comparisons(train)
    transposed = design.T.tocsr() if sparse.issparse(design) else design.T

    def objective(beta):
        score = design @ beta + offset
        margin = score[loss] - score[win]
        deriv = weight * expit(margin)
        gradient = np.bincount(loss, deriv, len(score)) - np.bincount(win, deriv, len(score))
        value = weight @ np.logaddexp(0, margin)
        return value + penalty * (beta @ beta) / 2, transposed @ gradient + penalty * beta

    return optimize(objective, design.shape[1])


def fit_listwise(design, train):
    codes = pd.factorize(train.campaign)[0]
    y = train.label.to_numpy(dtype=float)
    counts = np.bincount(codes, weights=y)
    transpose = design.T.tocsr()
    penalty = 45.0

    def objective(beta):
        scores = design @ beta
        peak = np.full(len(counts), -np.inf)
        np.maximum.at(peak, codes, scores)
        centered = scores - peak[codes]
        mass = np.exp(centered)
        norm = np.bincount(codes, weights=mass)
        value = counts @ np.log(norm) - y @ centered
        grad = mass * (counts / norm)[codes] - y
        return value + penalty * (beta @ beta) / 2, transpose @ grad + penalty * beta

    return optimize(objective, design.shape[1])
