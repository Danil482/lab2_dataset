"""Train candidates; choose using validation AUC only."""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from baseline import SETTINGS
from kairos_outreach.metric import within_campaign_auc_ci
from lab2.data import CATEGORIES, DEFAULT_DATA, KEYS, OUT, load_frame

CONFIGS = {
    "baseline": dict(kind="hgb", columns="baseline", **SETTINGS),
    "followers_lr": dict(kind="linear", columns="followers", C=0.1),
    "numeric_lr": dict(kind="linear", columns="engineered", C=0.1),
    "catboost_baseline_d4": dict(kind="cat", columns="baseline", depth=4, balanced=False),
    "hgb_engineered": dict(kind="hgb", columns="engineered", max_iter=300,
        learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=50, random_state=42,
        early_stopping=False, l2_regularization=5.0),
    "hgb_baseline_fixed": dict(kind="hgb", columns="baseline", max_iter=300,
        learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=50, random_state=42,
        early_stopping=False, l2_regularization=5.0),
    "hgb_engineered_auto": dict(kind="hgb", columns="engineered", **SETTINGS),
    "catboost_engineered_d4": dict(kind="cat", columns="engineered", depth=4, balanced=False),
    "catboost_engineered_d6": dict(kind="cat", columns="engineered", depth=6, balanced=True),
    "tfidf_only": dict(kind="text", columns="text", C=1.0),
    "tfidf_numeric_C01": dict(kind="text", columns="engineered", C=0.1),
    "tfidf_numeric_C1": dict(kind="text", columns="engineered", C=1.0),
    "ranker_engineered": dict(kind="rank", columns="engineered", depth=4, loss_function="PairLogit"),
    "minilm_numeric_lr": dict(kind="embed_linear", columns="engineered", C=0.1),
    "minilm_numeric_catboost": dict(kind="embed_cat", columns="engineered", depth=4, balanced=False),
    "minilm_ranker": dict(kind="embed_rank", columns="engineered", depth=4, loss_function="PairLogit"),
}
STAGES = {
    "tabular": [k for k, v in CONFIGS.items() if v["kind"] in ("hgb", "linear", "cat", "rank")],
    "text": [k for k, v in CONFIGS.items() if v["kind"] == "text"],
    "embedding": [k for k, v in CONFIGS.items() if v["kind"].startswith("embed")],
    "ablation": ["hgb_baseline_fixed", "hgb_engineered_auto"],
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def metrics(frame, scores):
    auc, lo, hi, n = within_campaign_auc_ci(frame.label, scores, frame.campaign)
    return dict(auc=auc, ci95=[lo, hi], campaigns=n, pairs=len(frame), replies=int(frame.label.sum()))


def columns(cache, config):
    if config["columns"] == "followers": return ["followers_log", "has_profile"]
    if config["columns"] == "baseline": return cache["baseline_columns"]
    return cache["numeric_columns"] + CATEGORIES


def cat_frame(frame, cols):
    x = frame[cols].copy()
    for c in cols:
        if c in CATEGORIES: x[c] = x[c].fillna("").astype(str)
        else: x[c] = x[c].fillna(-999.0)
    return x


def numeric_preprocessor(cols):
    nums = [c for c in cols if c not in CATEGORIES]
    cats = [c for c in cols if c in CATEGORIES]
    parts = [("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                keep_empty_features=True), StandardScaler()), nums)]
    if cats: parts.append(("categorical", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cats))
    return ColumnTransformer(parts, sparse_threshold=1.0)


def embedding_features(cache):
    from lab2.embed import load_embeddings
    vectors = load_embeddings(cache)
    # Profile and post content, plus similarity with the planned outreach.
    p, t, m = vectors["profile_text"], vectors["post_text"], vectors["message_text"]
    similarity = np.column_stack([np.sum(p*m, axis=1), np.sum(t*m, axis=1), np.sum(p*t, axis=1)])
    return np.hstack([p, t, similarity]).astype(np.float32)


def text_matrix(frame, train_mask):
    text = (frame.profile_text + " " + frame.post_text).tolist()
    train_text = [t for t, keep in zip(text, train_mask) if keep]
    vecs = [TfidfVectorizer(ngram_range=(1, 2), max_features=40000, min_df=3,
                           sublinear_tf=True, dtype=np.float32),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=15000,
                           min_df=3, sublinear_tf=True, dtype=np.float32)]
    matrices = []
    for vec in vecs:
        vec.fit(train_text); matrices.append(vec.transform(text))
    return vecs, sparse.hstack(matrices, format="csr")


def fit_candidate(name, cache, shared):
    cfg = CONFIGS[name]; frame = cache["frame"]
    train = (frame.split == "train").to_numpy(); val = (frame.split == "val").to_numpy()
    y = frame.loc[train, "label"].to_numpy(); cols = columns(cache, cfg)
    started = time.monotonic(); bundle = dict(config=cfg, columns=cols, signature=cache["signature"])
    kind = cfg["kind"]
    if kind == "hgb":
        # Advanced HGB takes numeric predictors; categorical variants use CatBoost.
        cols = [c for c in cols if c not in CATEGORIES]; bundle["columns"] = cols
        params = {k:v for k,v in cfg.items() if k not in ("kind", "columns")}
        model = HistGradientBoostingClassifier(**params).fit(frame.loc[train, cols], y)
        score = model.predict_proba(frame.loc[val, cols])[:, 1]
    elif kind in ("linear", "text", "embed_linear"):
        prep = None
        if cfg["columns"] != "text":
            prep = numeric_preprocessor(cols); prep.fit(frame.loc[train])
            x = sparse.csr_matrix(prep.transform(frame))
        else: x = sparse.csr_matrix((len(frame), 0), dtype=np.float32)
        if kind == "text":
            if "text" not in shared: shared["text"] = text_matrix(frame, train)
            vecs, text_x = shared["text"]; x = sparse.hstack([x, text_x], format="csr")
            bundle["vectorizers"] = vecs
        if kind == "embed_linear":
            if "embed" not in shared: shared["embed"] = embedding_features(cache)
            x = sparse.hstack([x, shared["embed"]], format="csr")
        model = LogisticRegression(C=cfg["C"], solver="liblinear", class_weight="balanced",
                                   random_state=42, max_iter=1500).fit(x[train], y)
        if np.max(model.n_iter_) >= 1500: raise RuntimeError(f"{name} did not converge")
        score = model.predict_proba(x[val])[:, 1]; bundle["preprocessor"] = prep
        bundle["iterations"] = model.n_iter_.tolist()
    else:
        from catboost import CatBoostClassifier, CatBoostRanker, Pool
        x = cat_frame(frame, cols)
        if kind.startswith("embed"):
            if "embed" not in shared: shared["embed"] = embedding_features(cache)
            vectors = shared["embed"]
            x = pd.concat([x, pd.DataFrame(vectors, columns=[f"embedding_{i}" for i in range(vectors.shape[1])])], axis=1)
        params = dict(iterations=500, depth=cfg["depth"], learning_rate=0.04, l2_leaf_reg=5,
                      random_seed=42, thread_count=4, verbose=False, allow_writing_files=False)
        cats = [c for c in x if c in CATEGORIES]
        if kind in ("rank", "embed_rank"):
            # Group IDs arrange training queries only and are never predictors.
            indices = np.flatnonzero(train)
            indices = indices[np.argsort(frame.loc[train, "campaign"].to_numpy(), kind="stable")]
            pool = Pool(x.iloc[indices], label=frame.iloc[indices].label,
                        group_id=frame.iloc[indices].campaign, cat_features=cats)
            model = CatBoostRanker(loss_function=cfg["loss_function"], **params).fit(pool)
            score = model.predict(x.loc[val])
        else:
            if cfg["balanced"]: params["auto_class_weights"] = "Balanced"
            model = CatBoostClassifier(loss_function="Logloss", **params).fit(x.loc[train], y, cat_features=cats)
            score = model.predict_proba(x.loc[val])[:, 1]
    bundle["model"] = model
    record = dict(config=cfg, validation=metrics(frame.loc[val], score),
                  seconds=time.monotonic()-started)
    joblib.dump(bundle, OUT / "models" / f"{name}.joblib", compress=3)
    np.save(OUT / "validation" / f"{name}.npy", score)
    write_json(OUT / "validation" / f"{name}.json", record)
    print(f"{name}: val AUC {record['validation']['auc']:.6f} ({record['seconds']:.1f}s)", flush=True)
    return record


def percentile_scores(frame, scores):
    # Label-free ranks make probabilities and ranker margins comparable.
    return pd.Series(np.asarray(scores), index=frame.index).groupby(frame.campaign).rank(pct=True).to_numpy()


def select(cache):
    frame = cache["frame"]; val = frame[frame.split == "val"]
    records, scores = {}, {}
    for name, cfg in CONFIGS.items():
        rec = json.loads((OUT / "validation" / f"{name}.json").read_text())
        if rec["config"] != cfg: raise RuntimeError(f"Configuration changed: {name}")
        bundle = joblib.load(OUT / "models" / f"{name}.joblib")
        if bundle["signature"] != cache["signature"]: raise RuntimeError("Stale model cache")
        scores[name] = np.load(OUT / "validation" / f"{name}.npy")
        records[name] = dict(members=[name], weights=[1.0], transform="identity", **rec["validation"])
    top = sorted(CONFIGS, key=lambda n: records[n]["auc"], reverse=True)[:3]
    number = 0
    for i, a in enumerate(top):
        for b in top[i+1:]:
            for weight in (0.25, 0.5, 0.75):
                number += 1; name = f"ensemble_{number}"
                s = weight*percentile_scores(val, scores[a])+(1-weight)*percentile_scores(val, scores[b])
                scores[name] = s
                records[name] = dict(members=[a,b], weights=[weight,1-weight],
                                     transform="campaign_percentile", **metrics(val, s))
    name = "ensemble_10"
    scores[name] = np.mean([percentile_scores(val, scores[n]) for n in top], axis=0)
    records[name] = dict(members=top, weights=[1/3]*3, transform="campaign_percentile", **metrics(val, scores[name]))
    winner = max(records, key=lambda n: records[n]["auc"])
    selection = dict(name=winner, signature=cache["signature"], criterion="validation within-campaign AUC",
                     train_refit=False, candidate_count=len(records), **records[winner])
    write_json(OUT / "validation_results.json", records)
    write_json(OUT / "selection.json", selection)
    pd.DataFrame([dict(name=n, split="val", **{k:r[k] for k in ("auc","ci95","pairs","replies","campaigns")})
                  for n,r in records.items()]).to_csv(OUT / "comparison_validation.csv", index=False)
    print(json.dumps(selection, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--stage", required=True, choices=[*STAGES, "select"])
    args = parser.parse_args()
    if (OUT / "final_test.json").exists() or (OUT / "selection.json").exists():
        raise SystemExit("Selection is frozen. Use a fresh results directory for a new study.")
    cache = load_frame(args.data)
    for p in ("models", "validation"): (OUT / p).mkdir(exist_ok=True)
    if args.stage == "select": return select(cache)
    shared = {}
    for name in STAGES[args.stage]:
        path = OUT / "validation" / f"{name}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["config"] != CONFIGS[name]: raise RuntimeError(f"Stale config: {name}")
            model = joblib.load(OUT / "models" / f"{name}.joblib")
            if model["signature"] != cache["signature"]: raise RuntimeError("Stale features")
            print(f"Already trained: {name}", flush=True)
            continue
        fit_candidate(name, cache, shared)


if __name__ == "__main__": main()
