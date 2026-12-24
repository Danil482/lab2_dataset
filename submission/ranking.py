"""Model development with campaign-aware losses and held-out people."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from scipy.optimize import minimize
from catboost import CatBoostRanker, CatBoostClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import sys
from sklearn.model_selection import StratifiedGroupKFold
from submission.train import predict, masses

blind = "--blind" in sys.argv
root = Path("results/v2/blind" if blind else "results/v2")
sets = json.loads((root / "sets.json").read_text())
cat = sets["categorical"]
b = pd.read_csv(root / "table.csv", float_precision="round_trip", dtype={k: str for k in cat})
b.rename(columns={"profile_msg": "bio_post_cos"}, inplace=True)
sets["extra"] = ["bio_post_cos" if k == "profile_msg" else k for k in sets["extra"]]
for k in cat:
    b[k] = b[k].fillna("missing")
assert set(b.split) == {"train", "test" if blind else "val"}
if blind:
    assert b.loc[b.split.eq("test"), "label"].isna().all()
tr = b[b.split.eq("train")]
texts = pd.read_csv(root / "texts.csv", keep_default_na=False)
z = np.load(root / "emb.npz")
assert len(b) == len(texts)
extra = sets["hybrid"] + sets["extra"]
num = [k for k in extra if k not in cat]


def linear(x, learn, hold):
    # All positive-negative comparisons in the same campaign. Cap the influence
    # of very large groups by dividing the loss by the negative count.
    i, j, w = [], [], []
    for _, g in learn.groupby("campaign"):
        pos = g.index[g.label.eq(1)]
        neg = g.index[g.label.eq(0)]
        if len(pos) and len(neg):
            i.append(np.repeat(pos, len(neg)))
            j.append(np.tile(neg, len(pos)))
            w.append(np.full(len(pos) * len(neg), 1 / len(neg)))
    i, j, w = map(np.concatenate, (i, j, w))

    def fun(beta):
        s = x @ beta
        d = s[j] - s[i]
        g = expit(d) * w
        grad = np.bincount(j, g, len(b)) - np.bincount(i, g, len(b))
        return np.logaddexp(0, d) @ w + beta @ beta / 2, x.T @ grad + beta

    result = minimize(
        fun, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 65}
    )
    assert np.isfinite(result.fun)
    return x[hold.index] @ result.x


def matrices(learn):
    im = SimpleImputer(add_indicator=True).fit(learn[num])
    x = im.transform(b[num])
    x = np.clip(StandardScaler().fit(x[learn.index]).transform(x), -4, 4) * 0.18
    cats = OneHotEncoder(handle_unknown="ignore").fit(learn[cat]).transform(b[cat])
    base = sparse.hstack([x, cats], format="csr")
    bio = z["bio"]
    post = z["post"]
    msg = z["msg"]
    vec = sparse.csr_matrix(np.hstack([bio, post, bio * msg * 10, post * msg * 10]))
    return base, vec


def fit(learn, hold):
    assert set(learn.person).isdisjoint(hold.person)
    o = predict(learn, hold, sets, ["hist_fixed", "cat_hybrid", "ensemble"])
    train = learn.sort_values("campaign")
    cfg = dict(
        depth=5,
        learning_rate=0.055,
        iterations=160,
        l2_leaf_reg=6,
        random_seed=42,
        thread_count=5,
        verbose=False,
        allow_writing_files=False,
    )
    for name, loss, cols in [
        ("pair", "PairLogit", sets["hybrid"]),
        ("query", "QuerySoftMax", num),
        ("rich", "Logloss", extra),
    ]:
        if loss == "Logloss":
            model = CatBoostClassifier(**cfg, cat_features=cat).fit(train[cols], train.label)
            o[name] = model.predict_proba(hold[cols])[:, 1]
        else:
            model = CatBoostRanker(**cfg, loss_function=loss).fit(
                train[cols], train.label, group_id=train.campaign
            )
            o[name] = model.predict(hold[cols])
    base, vec = matrices(learn)
    o["linear"] = linear(base, learn, hold)
    o["vectors"] = linear(sparse.hstack([base, vec], format="csr"), learn, hold)
    ranks = o.groupby(hold.campaign).rank(pct=True)
    for name, keys in dict(
        tree_mix=["cat_hybrid", "rich", "query", "pair"],
        wide_mix=["cat_hybrid", "rich", "query", "pair", "vectors", "hist_fixed"],
        rank_mix=["pair", "query", "vectors"],
        stack=["ensemble", "vectors"],
    ).items():
        o[name] = ranks[keys].mean(axis=1)
    assert np.isfinite(o.values).all()
    return o
