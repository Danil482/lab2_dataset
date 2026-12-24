"""Kairos Outreach. Run python solution_v11.py in the official lab repository."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from kairos_outreach.data import DATA_DIR, load_pairs
from kairos_outreach.metric import campaign_counts, within_campaign_auc, within_campaign_auc_ci
from v11_features import (log, read_data, list_features, profile_features, percentiles,
                          list_offsets, recency, list_recency, indicator, encode_text)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/predictions/solution_v11.csv"
REPORT = ROOT / "results/v11"


def linear(x, y, campaigns, pairwise=False):
    """Fit either a campaign softmax or logistic loss on all within-campaign pairs."""
    g, names = pd.factorize(campaigns)
    positives = np.bincount(g, weights=y)
    sizes = np.bincount(g)
    weight = np.sqrt(sizes)
    weight /= np.average(weight, weights=positives)
    if pairwise:
        # Keep only indices. No dense matrix of pair differences is needed.
        pos, neg = [], []
        for j in range(len(names)):
            a = np.flatnonzero((g == j) & (y == 1))
            b = np.flatnonzero((g == j) & (y == 0))
            pos.append(np.repeat(a, len(b)))
            neg.append(np.tile(b, len(a)))
        pos, neg = np.concatenate(pos), np.concatenate(neg)

    def loss(beta):
        s = x @ beta
        if pairwise:
            gap = s[neg] - s[pos]
            value = np.logaddexp(0, gap).mean() * 500
            p = expit(gap) * (500 / len(gap))
            grad = np.bincount(neg, p, minlength=len(s)) - np.bincount(pos, p, minlength=len(s))
        else:
            peak = np.full(len(names), -np.inf)
            np.maximum.at(peak, g, s)
            shifted = s - peak[g]
            e = np.exp(shifted)
            total = np.bincount(g, weights=e)
            value = np.sum(weight[g] * y * (np.log(total[g]) - shifted))
            grad = weight[g] * (positives[g] * e / total[g] - y)
        return value + 50 * (beta @ beta), x.T @ grad + 100 * beta

    result = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def standardize(data, fit):
    filled = data.fillna(data.loc[fit].median()).fillna(0)
    return StandardScaler().fit(filled.loc[fit]).transform(filled).clip(-5, 5)


def predict(d, base, y, target, diagnose=False):
    fit = y.index
    if "label" in d or set(d.person.loc[fit]) & set(d.person.loc[target]):
        raise ValueError("Check features and person split")
    scores = pd.DataFrame(index=target)
    log("Training the official baseline for comparison")
    baseline = HistGradientBoostingClassifier(max_iter=300, learning_rate=.03, max_leaf_nodes=15,
                                              min_samples_leaf=50, random_state=42)
    baseline.fit(base.loc[fit], y)
    scores["baseline"] = baseline.predict_proba(base.loc[target])[:, 1]

    log("Building list groups, recency and TF-IDF from this training fold")
    common = list_features(d, fit).join(profile_features(d)).join(percentiles(d, fit))
    original = common.join(recency(d, fit))
    data = original.join(list_recency(d, fit))
    z = standardize(data, fit)
    offsets = list_offsets(d, fit)
    camp = indicator(d.campaign, fit)
    gap = standardize(data[["gap_feed_latest", "gap_own_latest"]], fit).clip(-2, 2)
    slopes = hstack([2 * camp.multiply(col[:, None]) for col in gap.T], format="csr")
    bio = 5 * encode_text(d.bio, fit)
    career = 4 * encode_text(d.career, fit)
    full = hstack([z, offsets, slopes, bio, career], format="csr")
    groups = d.campaign.loc[fit]

    def score(x, pairwise=False):
        coef = linear(x[fit], y.to_numpy(), groups, pairwise)
        return x[target] @ coef

    if diagnose:
        scores["old_numeric"] = score(standardize(original, fit))
        scores["list_recency"] = score(z)
        scores["offsets"] = score(hstack([z, offsets], format="csr"))
        scores["slopes"] = score(hstack([z, offsets, slopes], format="csr"))
        scores["bio"] = score(hstack([z, offsets, slopes, bio], format="csr"))

    log("Training the campaign softmax and all-pairs ranker")
    scores["choice"] = score(full)
    scores["pairwise"] = score(full, pairwise=True)
    tree = HistGradientBoostingClassifier(max_iter=100, learning_rate=.05, max_leaf_nodes=6,
        min_samples_leaf=60, l2_regularization=7, early_stopping=False, random_state=42)
    tree.fit(data.loc[fit], y)
    scores["tree"] = tree.decision_function(data.loc[target])
    # Each candidate combines only recipients from one campaign and one split.
    rank = scores.groupby([d.split, d.campaign]).rank(pct=True)
    scores["pair_mix"] = .75 * rank.choice + .25 * rank.pairwise
    scores["tree_mix"] = .75 * rank.choice + .25 * rank.tree
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Non-finite score")
    return scores


def cross_validate(d, base, y):
    folds = StratifiedGroupKFold(4, shuffle=True, random_state=42)
    rows, weights, start = [], [], perf_counter()
    for i, (a, b) in enumerate(folds.split(d, y, d.person), 1):
        log(f"Fold {i}/4 | fit {len(a)}, held out {len(b)}")
        scores = predict(d, base, y.loc[a], b, diagnose=True)
        tables = {c: campaign_counts(y.loc[b], scores[c], d.campaign.loc[b]) for c in scores}
        total = tables["baseline"].twos.sum()
        rows.append({c: g.concordant.sum()/total for c, g in tables.items()})
        weights.append(total)
        log(" | ".join(f"{c} {v:.4f}" for c, v in rows[-1].items()))
        log(f"Remaining CV ~{(perf_counter()-start)*(4-i)/i:.0f}s")
    table = pd.DataFrame(rows, index=["fold1", "fold2", "fold3", "fold4"]).T
    table["pooled"] = np.average(table, axis=1, weights=weights)
    table["vs_baseline"] = table.pooled - table.loc["baseline", "pooled"]
    print(table.round(5).to_string(), flush=True)
    table.to_csv(REPORT / "cv_scores.csv")
    effects = {"list_recency": ("list_recency", "old_numeric"),
               "campaign_list_offsets": ("offsets", "list_recency"),
               "local_recency_slopes": ("slopes", "offsets"),
               "profile_tfidf": ("bio", "slopes"),
               "career_tfidf": ("choice", "bio"),
               "pair_mix": ("pair_mix", "choice"),
               "tree_mix": ("tree_mix", "choice")}
    deltas = pd.DataFrame({k: table.loc[a] - table.loc[b] for k, (a, b) in effects.items()}).T
    deltas = deltas.drop(columns="vs_baseline")
    deltas["positive_folds"] = (deltas.iloc[:, :4] > 0).sum(axis=1)
    log("Paired AUC changes. Positive values mean an improvement")
    print(deltas.round(5).to_string(), flush=True)
    deltas.to_csv(REPORT / "ablation.csv")


def evaluate(path):
    # Re-read the saved predictions and use the exact scoring function from evaluate.py.
    truth = load_pairs()
    pred = pd.read_csv(path)
    if not pred.pair.is_unique or not np.isfinite(pred.score).all():
        raise ValueError("Invalid prediction file")
    results = {}
    for part in ["val", "test"]:
        d = truth[truth.split == part].merge(pred, on="pair", how="left", validate="one_to_one")
        if d.score.isna().any():
            raise ValueError(f"Missing scores for {part}")
        auc, lo, hi, n = within_campaign_auc_ci(d.label, d.score, d.campaign)
        results[part] = dict(auc=float(auc), low=float(lo), high=float(hi), campaigns=int(n))
    return results


def main():
    df, base = read_data()
    parts = json.loads((DATA_DIR / "split.json").read_text(encoding="utf-8"))["parts"]
    if not df.pair.is_unique or df.groupby("person").split.nunique().max() != 1:
        raise ValueError("Duplicate pairs or overlapping people")
    for part in ["train", "val", "test"]:
        if set(df.person[df.split == part]) != set(parts[part]):
            raise ValueError("Unexpected split")
    train, val = df.split.eq("train"), df.split.eq("val")
    y = df.label[train].copy()
    y_val = df.label[val].copy()
    df = df.drop(columns="label")
    REPORT.mkdir(parents=True, exist_ok=True)
    cross_validate(df[train].reset_index(drop=True), base[train].reset_index(drop=True),
                   y.reset_index(drop=True))
    log("Refitting on train only")
    scores = predict(df, base, y, df.index[~train])
    candidates = ["choice", "pair_mix", "tree_mix"]
    auc = {c: within_campaign_auc(y_val, scores.loc[y_val.index, c], df.campaign[val])
           for c in ["baseline"] + candidates}
    for c, value in auc.items():
        log(f"VAL {c}: {value:.5f}")
    # The official baseline is a benchmark, not a fallback for our submission.
    best = max(candidates, key=auc.get)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.loc[~train, ["pair"]].assign(score=scores[best]).to_csv(OUT, index=False)
    (REPORT / "selection.json").write_text(json.dumps(dict(validation=auc, selected=best), indent=2))
    log(f"Locked {best}, saved {OUT}")
    results = evaluate(OUT)
    (REPORT / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nFINAL | {best} | AUC inside a campaign")
    for part, r in results.items():
        print(f"{part.upper():4}  AUC = {r['auc']:.5f}   95% CI [{r['low']:.4f}, {r['high']:.4f}]")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
