"""Validation-only search and checkpoint scores for the outreach models."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer

from kairos_outreach.metric import within_campaign_auc
from outreach_features import CATEGORIES
from ranking_diagnostics import REFERENCE_BUDGET, campaign_average_precision, review_curve


SEED = 42
TREE_GRID = tuple(product((4, 5, 6), (0.035, 0.07, 0.12), (4.0, 8.0)))
TREE_ROUNDS = ((75, 6), (225, 2), (450, 1))
LINEAR_C = (0.05, 0.25, 1.0, 4.0, 16.0)
TEXT_SETTINGS = {
    "lead": dict(analyzer="word", ngram_range=(1, 2), max_features=8000),
    "profile": dict(analyzer="char_wb", ngram_range=(3, 5), max_features=18000),
    "posts": dict(analyzer="word", ngram_range=(1, 2), max_features=22000),
}


def tree_steps(total: int) -> list[int]:
    return sorted({1, total, *range(25, total, 25)})


@dataclass
class FittedVariant:
    name: str
    trial: str
    round_number: int
    budget: int
    unit: str
    step: int
    auc: float
    val_scores: dict[int, np.ndarray]
    predict_at: Callable[[pd.Index, int], np.ndarray]

    @property
    def validation(self) -> np.ndarray:
        return self.val_scores[self.step]

    def predict(self, rows: pd.Index) -> np.ndarray:
        return self.predict_at(rows, self.step)


class TrialLog:
    FIELDS = (
        "model", "trial", "round", "budget", "unit", "parameters", "best_iteration", "val_auc", "val_ap",
        "val_f1_top_10_pct", "val_accuracy_top_10_pct", "val_reply_rate",
    )

    def __init__(self, path: Path, val: pd.DataFrame) -> None:
        self.path = path
        self.val = val
        self.labels = val["label"].to_numpy()
        self.campaigns = val["campaign"].to_numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=self.FIELDS).writeheader()

    def record(self, name, trial, round_number, budget, unit, params, scores, predict_at, *, fixed_step=None):
        aucs = {step: within_campaign_auc(self.labels, score, self.campaigns) for step, score in scores.items()}
        if not all(np.isfinite(auc) for auc in aucs.values()):
            raise ValueError(f"Validation AUC is undefined for {name}.")
        step = fixed_step if fixed_step is not None else max(aucs, key=lambda it: (aucs[it], -it))
        overview = review_curve(self.val, scores[step], [REFERENCE_BUDGET])[REFERENCE_BUDGET]
        ap, _ = campaign_average_precision(self.val, scores[step])
        with self.path.open("a", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=self.FIELDS).writerow({
                "model": name, "trial": trial, "round": round_number, "budget": budget, "unit": unit,
                "parameters": json.dumps(params, sort_keys=True), "best_iteration": step,
                "val_auc": aucs[step], "val_ap": ap, "val_f1_top_10_pct": overview["f1"],
                "val_accuracy_top_10_pct": overview["accuracy"], "val_reply_rate": self.labels.mean(),
            })
        return FittedVariant(name, trial, round_number, budget, unit, step, aucs[step], scores, predict_at)


def tree_predictor(model, frame: pd.DataFrame, threads: int):
    options = {"prediction_type": "RawFormulaVal"} if isinstance(model, CatBoostClassifier) else {}

    def predict(rows: pd.Index, step: int) -> np.ndarray:
        return np.asarray(model.predict(
            frame.loc[rows], ntree_end=step, thread_count=threads, **options,
        )).ravel()

    return predict


def catboost_training_pool(frame, train, comparisons, weights, threads, *, classifier=False):
    grouping = {} if classifier else {"group_id": train["campaign"], "pairs": comparisons, "pairs_weight": weights}
    return Pool(frame.loc[train["row"]], label=train["label"], cat_features=list(CATEGORIES),
                thread_count=threads, **grouping)


def search_catboost(name, frame, train, comparisons, weights, log: TrialLog, threads, *, classifier=False):
    objective = "Logloss" if classifier else "PairLogit"
    estimator = CatBoostClassifier if classifier else CatBoostRanker
    pool = catboost_training_pool(frame, train, comparisons, weights, threads, classifier=classifier)
    configs = {f"{index:02}": dict(depth=depth, learning_rate=rate, l2_leaf_reg=l2)
               for index, (depth, rate, l2) in enumerate(TREE_GRID, 1)}
    active = list(configs)
    round_winners = []
    for round_number, (budget, survivors) in enumerate(TREE_ROUNDS, 1):
        candidates = []
        for trial in active:
            params = {**configs[trial], "loss_function": objective, "random_seed": SEED}
            model = estimator(**params, iterations=budget, verbose=False,
                              allow_writing_files=False, thread_count=threads).fit(pool)
            predict = tree_predictor(model, frame, threads)
            scores = {step: predict(log.val.index, step) for step in tree_steps(model.tree_count_)}
            candidates.append(log.record(name, trial, round_number, budget, "trees", params, scores, predict))
        candidates.sort(key=lambda result: (-result.auc, result.step, result.trial))
        best = candidates[0]
        round_winners.append(best)
        active = [result.trial for result in candidates[:survivors]]
        print(f"{name}: {len(candidates)} trials at {budget} trees, best val AUC {best.auc:.4f} "
              f"at {best.step} trees (configuration {best.trial}).", flush=True)
    selected = min(round_winners, key=lambda result: (-result.auc, result.step, result.budget, result.trial))
    print(f"{name}: selected configuration {selected.trial} from the {selected.budget}-tree fit "
          f"at step {selected.step} (val AUC {selected.auc:.4f}).", flush=True)
    return selected


def text_transformer(train: pd.DataFrame):
    vectorizers = {}
    for name, params in TEXT_SETTINGS.items():
        vectorizer = TfidfVectorizer(**params, sublinear_tf=True, dtype=np.float64)
        texts = train[name].unique()
        analyze = vectorizer.build_analyzer()
        if any(analyze(text) for text in texts):
            vectorizers[name] = vectorizer.fit(texts)
    if not vectorizers:
        raise ValueError("Training lead, profile and post fields contain no TF-IDF features.")

    def transform(documents: pd.DataFrame) -> sparse.csr_matrix:
        return sparse.hstack([vec.transform(documents[name]) for name, vec in vectorizers.items()], format="csr")

    return transform


def pairwise_logistic(difference, weights, regularization: float) -> tuple[dict[int, np.ndarray], int]:
    # One oriented pair has the same loss as its reversed counterpart with the opposite label.
    # This scale preserves the symmetric logistic objective without duplicating the sparse matrix.
    l2 = 1.0 / (2 * regularization * weights.sum())
    probability = weights / weights.sum()

    def objective(coef):
        margin = difference @ coef
        value = probability @ np.logaddexp(0, -margin) + 0.5 * l2 * (coef @ coef)
        gradient = -(difference.T @ (probability * expit(-margin))) + l2 * coef
        return float(value), gradient

    initial = np.zeros(difference.shape[1], dtype=np.float64)
    checkpoints = {0: initial}
    step = 0

    def record(coef):
        nonlocal step
        step += 1
        if step in (1, 5, 10) or step % 25 == 0:
            checkpoints[step] = coef.copy()

    fit = minimize(
        objective, initial, jac=True, method="L-BFGS-B", callback=record,
        options={"maxiter": 500, "maxls": 50, "gtol": 1e-4, "ftol": 64 * np.finfo(float).eps},
    )
    if not np.isfinite(fit.x).all() or not np.isfinite(fit.fun):
        raise ValueError("Pairwise logistic optimization produced non-finite weights.")
    checkpoints[int(fit.nit)] = fit.x.copy()
    return checkpoints, int(fit.status)


def search_sparse_text(documents: pd.DataFrame, train_rows, comparisons, weights, log: TrialLog) -> FittedVariant:
    transform = text_transformer(documents.loc[train_rows])
    training = transform(documents.loc[train_rows])
    positive, negative = comparisons.T
    difference = training[positive] - training[negative]
    del training
    validation = transform(documents.loc[log.val.index])
    candidates = []
    for regularization in LINEAR_C:
        coefs, status = pairwise_logistic(difference, weights, regularization)
        scores = {step: validation @ coef for step, coef in coefs.items()}

        def predict(rows: pd.Index, step: int, checkpoints=coefs) -> np.ndarray:
            return transform(documents.loc[rows]) @ checkpoints[step]

        checkpoint = log.record(
            "sparse_text", f"C={regularization:g}", 1, 500, "optimizer", {"C": regularization, "status": status},
            scores, predict,
        )
        candidates.append(checkpoint)
        print(f"sparse_text C={regularization:g}: val AUC {checkpoint.auc:.4f} at step {checkpoint.step}.", flush=True)
    return max(candidates, key=lambda result: (result.auc, -result.step))
