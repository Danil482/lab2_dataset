"""Precision-recall and review-budget diagnostics for campaign rankings."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


REFERENCE_BUDGET = 0.10
REVIEW_BUDGETS = (0.0, 0.05, REFERENCE_BUDGET, 0.20, 0.50, 1.0)


def campaign_ap_counts(rows: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    labels = rows["label"].to_numpy()
    parts = []
    for campaign, indices in rows.groupby("campaign", sort=True).indices.items():
        y = labels[indices]
        replies = y.sum()
        if 0 < replies < len(y):
            parts.append((campaign, replies, replies / len(y), average_precision_score(y, scores[indices])))
    return pd.DataFrame(parts, columns=["campaign", "replies", "reference", "ap"]).set_index("campaign")


def campaign_average_precision(rows: pd.DataFrame, scores: np.ndarray) -> tuple[float, float]:
    """Return reply-weighted AP and the constant-score AP over comparable campaigns."""
    parts = campaign_ap_counts(rows, scores)
    return (float(np.average(parts["ap"], weights=parts["replies"])),
            float(np.average(parts["reference"], weights=parts["replies"])))


def rank_bounds(rows: pd.DataFrame, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ranked = rows[["campaign", "label"]].assign(score=scores)
    groups = ranked.groupby("campaign")["score"]
    first = groups.rank(ascending=False, method="min").to_numpy()
    last = groups.rank(ascending=False, method="max").to_numpy()
    size = groups.transform("size").to_numpy()
    return first, last, size


def selection_share(first: np.ndarray, last: np.ndarray, size: np.ndarray, budget: float) -> np.ndarray:
    # A tie spanning the cutoff shares the remaining places uniformly.
    cutoff = np.ceil(budget * size)
    return np.clip((cutoff - first + 1) / (last - first + 1), 0, 1)


def campaign_confusion(rows: pd.DataFrame, scores: np.ndarray, budget: float) -> pd.DataFrame:
    labels = rows["label"].to_numpy()
    included = selection_share(*rank_bounds(rows, scores), budget)
    return pd.DataFrame({
        "campaign": rows["campaign"].to_numpy(),
        "tp": labels * included, "fp": (1 - labels) * included,
        "fn": labels * (1 - included), "tn": (1 - labels) * (1 - included),
    }).groupby("campaign").sum()


def review_curve(rows: pd.DataFrame, scores: np.ndarray, budgets: Iterable[float]) -> dict[float, dict]:
    """Evaluate top fractions per campaign, averaging over any ties at each cutoff."""
    bounds = rank_bounds(rows, scores)
    labels = rows["label"].to_numpy()
    curve = {}
    for budget in budgets:
        included = selection_share(*bounds, budget)
        tp = float(labels @ included)
        fp = float((1 - labels) @ included)
        fn = float(labels @ (1 - included))
        tn = float((1 - labels) @ (1 - included))
        curve[budget] = {
            "budget_fraction": budget,
            "selected_count": round(tp + fp),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "accuracy": (tp + tn) / len(labels),
            "cost_fp_10": 10 * fp + fn,
            "cost_fn_10": fp + 10 * fn,
        }
    return curve


def choose_budgets(curve: dict[float, dict]) -> dict[str, float]:
    return {
        "best_f1": max(curve, key=lambda fraction: (curve[fraction]["f1"], -fraction)),
        "cost_fp_10": min(curve, key=lambda fraction: (curve[fraction]["cost_fp_10"], fraction)),
        "cost_fn_10": min(curve, key=lambda fraction: (curve[fraction]["cost_fn_10"], fraction)),
    }
