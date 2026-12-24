"""Export the five validation learning plots and their campaign-bootstrap data."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from kairos_outreach.metric import campaign_counts
from model_search import FittedVariant, SEED
from ranking_diagnostics import REFERENCE_BUDGET, campaign_ap_counts, campaign_confusion
from results_summary import METHODS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


PLOT_TITLES = {
    "roc_auc": "Within-campaign ROC-AUC",
    "ap": "Reply-weighted average precision",
    "f1": "F1 at the top 10%",
    "reply_rate": "Share of recipients who replied",
    "accuracy": "Accuracy at the top 10%",
}
COLORS = ("#284B63", "#8A4F69", "#117C70", "#006BBB", "#B25500", "#6247AA", "#B32246", "#3A8038", "#806400")


def ratio_interval(numerator, denominator, draws: np.ndarray) -> tuple[float, float, float]:
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    boot = numerator[draws].sum(axis=1) / denominator[draws].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(numerator.sum() / denominator.sum()), float(low), float(high)


class CampaignIntervals:
    def __init__(self, rows: pd.DataFrame) -> None:
        self.rows = rows
        counts = rows.groupby("campaign")["label"].agg(size="size", replies="sum")
        mixed = ((counts["replies"] > 0) & (counts["replies"] < counts["size"])).sum()
        self.mixed_draws = np.random.default_rng(SEED).integers(mixed, size=(1000, mixed))
        self.all_draws = np.random.default_rng(SEED).integers(len(counts), size=(1000, len(counts)))
        self.reply_rate = ratio_interval(counts["replies"], counts["size"], self.all_draws)

    def at(self, scores: np.ndarray) -> dict[str, tuple[float, float, float]]:
        counts = campaign_counts(self.rows["label"], scores, self.rows["campaign"])
        ap = campaign_ap_counts(self.rows, scores)
        conf = campaign_confusion(self.rows, scores, REFERENCE_BUDGET)
        return {
            "roc_auc": ratio_interval(counts["concordant"], counts["twos"], self.mixed_draws),
            "ap": ratio_interval(ap["ap"] * ap["replies"], ap["replies"], self.mixed_draws),
            "f1": ratio_interval(2 * conf["tp"], 2 * conf["tp"] + conf["fp"] + conf["fn"], self.all_draws),
            "accuracy": ratio_interval(conf["tp"] + conf["tn"], conf.sum(axis=1), self.all_draws),
        }


def plot_metric(path: Path, metric: str, data: pd.DataFrame, maximum_trees: int, reply_rate) -> None:
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(11.5, 5.3), width_ratios=(2.1, 1))
    for axis, unit, xlabel in zip(axes, ("trees", "optimizer"), ("Trees", "L-BFGS iteration")):
        for color, (model, points) in zip(COLORS, data[data["unit"].eq(unit)].groupby("model", sort=False)):
            points = points.sort_values("iteration")
            style = "--" if model in ("baseline_sparse", "ensemble") else "-"
            axis.plot(points["iteration"], points["value"], style, color=color, lw=1.6, label=METHODS[model])
            axis.fill_between(points["iteration"], points["q025"], points["q975"], color=color, alpha=0.07)
            selected = points[points["selected"]]
            axis.scatter(selected["iteration"], selected["value"], color=color, s=22, zorder=3)
        follower = data[data["model"].eq("followers")].iloc[0]
        axis.axhline(follower["value"], color="#656B76", lw=1.2, ls=":", label="Followers only")
        axis.axhspan(follower["q025"], follower["q975"], color="#656B76", alpha=0.08)
        if metric == "accuracy":
            rate, low, high = reply_rate
            axis.axhline(1 - rate, color="#272B34", lw=1.1, ls="-.", label="Always predict no reply")
            axis.axhspan(1 - high, 1 - low, color="#272B34", alpha=0.05)
        axis.set_xlabel(xlabel)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["right", "top"]].set_visible(False)
    axes[0].set_xlim(0, maximum_trees + 6)
    axes[0].set_ylabel(PLOT_TITLES[metric])
    legend = {}
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        legend.update(dict(zip(labels, handles)))
    figure.legend(legend.values(), legend.keys(), loc="lower center", bbox_to_anchor=(0.5, 0.045),
                  ncol=4, frameon=False, fontsize=8.5)
    figure.text(0.5, 0.02, "Dots mark selected iterations. Bands show pointwise 2.5th–97.5th bootstrap percentiles.",
                ha="center", fontsize=9, color="#42495A")
    figure.suptitle(f"Validation learning curves: {PLOT_TITLES[metric]}", fontweight="bold")
    figure.tight_layout(rect=(0.0, 0.17, 1.0, 0.93))
    figure.savefig(path, dpi=175, facecolor="white")
    plt.close(figure)


def plot_reply_rate(path: Path, reply_rate, maximum_trees: int) -> None:
    rate, low, high = reply_rate
    figure, axis = plt.subplots(figsize=(8, 3.8))
    axis.axhspan(low, high, color="#006BBB", alpha=0.15, label="2.5th–97.5th bootstrap percentiles")
    axis.axhline(rate, color="#006BBB", lw=1.8, label=f"Validation reply rate ({rate:.2%})")
    axis.set(xlim=(0, maximum_trees), xlabel="Trees", ylabel="Share of recipients who replied",
             title="Reply rate in the validation set")
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.legend(frameon=False, loc="upper right")
    axis.spines[["right", "top"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=175, facecolor="white")
    plt.close(figure)


def write_learning_curves(out: Path, val: pd.DataFrame, variants: list[FittedVariant]) -> None:
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    intervals = CampaignIntervals(val)
    records = []
    for model in variants:
        for iteration, scores in sorted(model.val_scores.items()):
            for metric, (value, low, high) in intervals.at(scores).items():
                records.append({
                    "model": model.name, "trial": model.trial, "round": model.round_number, "fit_budget": model.budget,
                    "unit": model.unit, "iteration": iteration,
                    "selected": iteration == model.step, "metric": metric, "value": value, "q025": low, "q975": high,
                })
    prevalence, low, high = intervals.reply_rate
    records.append({"model": "validation", "trial": "", "round": 0, "fit_budget": 0, "unit": "reference", "iteration": 0,
                    "selected": False, "metric": "reply_rate", "value": prevalence, "q025": low, "q975": high})
    rows = pd.DataFrame.from_records(records)
    rows.to_csv(out / "learning_curves.csv", index=False)
    maximum_trees = int(rows[rows["unit"].eq("trees")]["iteration"].max())
    for metric in PLOT_TITLES:
        path = plots / f"{metric}.png"
        if metric == "reply_rate":
            plot_reply_rate(path, intervals.reply_rate, maximum_trees)
        else:
            plot_metric(path, metric, rows[rows["metric"].eq(metric)], maximum_trees, intervals.reply_rate)
