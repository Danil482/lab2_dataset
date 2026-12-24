"""Render the experiment summary next to the metrics and prediction files."""

from __future__ import annotations

import csv
from pathlib import Path


METHODS = {
    "baseline": "Official baseline",
    "followers": "Followers only",
    "ranker_tabular": "Tabular CatBoost",
    "ranker_text": "CatBoost with text features",
    "ranker_overlap": "CatBoost with word overlap",
    "classifier_text": "CatBoostClassifier with text features",
    "ranker_semantic": "CatBoost with E5 similarities",
    "sparse_text": "Sparse TF-IDF ranker",
    "baseline_sparse": "Baseline and TF-IDF blend",
    "ensemble": "Three-model blend",
}
RELEASE_COUNTS = {
    "train": {"people": 7131, "pairs": 22129, "replies": 514},
    "val": {"people": 892, "pairs": 2639, "replies": 59},
    "test": {"people": 891, "pairs": 2727, "replies": 74},
}


def format_interval(metric: dict | None, key: str, spec: str) -> str:
    if metric is None:
        return "—"
    lo, hi = metric["ci95"]
    return f"{metric[key]:{spec}} [{lo:{spec}}, {hi:{spec}}]"


def write_metrics_csv(path: Path, selected: str | None, scores: dict, configurations: dict) -> None:
    fields = (
        "model", "model_name", "split", "auc", "auc_ci95_low", "auc_ci95_high",
        "delta_vs_baseline", "delta_ci95_low", "delta_ci95_high", "campaigns", "selected_on_val",
        "ap", "constant_ap", "precision_top_10_pct", "recall_top_10_pct", "f1_top_10_pct",
        "trial", "round", "fit_budget", "iteration", "iteration_unit", "reply_rate", "accuracy_top_10_pct",
        "ap_ci95_low", "ap_ci95_high", "f1_ci95_low", "f1_ci95_high",
        "accuracy_ci95_low", "accuracy_ci95_high", "reply_rate_ci95_low", "reply_rate_ci95_high",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, title in METHODS.items():
            for split, model_metrics in scores.items():
                row = {"model": name, "model_name": title, "split": split}
                if name in model_metrics:
                    metric = model_metrics[name]
                    auc_low, auc_high = metric["ci95"]
                    delta = metric["delta_vs_baseline"]
                    delta_low, delta_high = delta["ci95"]
                    top = metric.get("top_10_pct", {})
                    config = configurations.get(name, {})
                    row.update(
                        auc=metric["auc"], auc_ci95_low=auc_low, auc_ci95_high=auc_high,
                        delta_vs_baseline=delta["auc_delta"], delta_ci95_low=delta_low, delta_ci95_high=delta_high,
                        campaigns=metric["campaigns"], selected_on_val=name == selected,
                        ap=metric.get("ap"), constant_ap=metric.get("constant_ap"),
                        precision_top_10_pct=top.get("precision"), recall_top_10_pct=top.get("recall"),
                        f1_top_10_pct=top.get("f1"),
                        trial=config.get("trial"), iteration=config.get("iteration"), iteration_unit=config.get("unit"),
                        round=config.get("round"), fit_budget=config.get("fit_budget"),
                        reply_rate=metric.get("reply_rate"), accuracy_top_10_pct=top.get("accuracy"),
                    )
                    for kind in ("ap", "f1", "accuracy", "reply_rate"):
                        bounds = metric.get("intervals", {}).get(kind)
                        if bounds is not None:
                            row[f"{kind}_ci95_low"], row[f"{kind}_ci95_high"] = bounds
                writer.writerow(row)


def write_budget_csv(path: Path, rows: list[dict]) -> None:
    fields = (
        "model", "split", "policy", "budget_fraction", "selected_count",
        "tp", "fp", "fn", "tn", "precision", "recall", "f1", "accuracy", "cost_fp_10", "cost_fn_10",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(out: Path, metrics: dict | None) -> None:
    lines = ["# Результаты Kairos Outreach", ""]
    if metrics is None:
        lines.append("Ожидается первый запуск на данных курса. Прочерки обозначают метрики, которые предстоит измерить.")
        selected = None
        validation = test = {}
        counts = RELEASE_COUNTS
    else:
        selected = metrics["selected"]
        validation = metrics["validation"]
        test = metrics["test"]["models"]
        counts = metrics["data_counts"]
        lines.append(f"По AUC на `val` выбрана модель **{METHODS[selected]}**.")
        if counts != RELEASE_COUNTS:
            lines.append("Размеры входных выборок отличаются от размеров опубликованного релиза.")
        lo, hi = metrics["test"]["delta"]["ci95"]
        if lo > 0:
            lines.append("95%-й интервал разницы с baseline на `test` целиком выше нуля.")
        elif hi < 0:
            lines.append("95%-й интервал разницы с baseline на `test` целиком ниже нуля.")
        else:
            lines.append("95%-й интервал разницы с baseline на `test` включает ноль.")

    lines.extend([
        "",
        "[Сводные метрики в CSV](metrics.csv) · [Результаты выбора доли получателей](budget_metrics.csv)",
        "",
        "В каждой ячейке с метрикой указаны значение и 95%-й доверительный интервал. "
        "AUC считается внутри кампаний. Δ AUC — разница с локальным baseline на той же выборке. "
        "Интервалы строятся бутстрэпом по кампаниям, для разницы модели сравниваются на одних и тех же выборках кампаний.",
        "В CSV также есть AP, усреднённая по кампаниям с весом по числу ответов, и precision, recall, F1 и accuracy "
        "для верхних 10% каждой кампании. Доли отбора для сценариев с разной ценой ошибок зафиксированы по `val`.",
        "",
        "| Модель | AUC на val | Δ AUC на val | AUC на test | Δ AUC на test | Прогнозы |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for name, title in METHODS.items():
        val_metrics = validation.get(name, {})
        test_metrics = test.get(name, {})
        if name == selected:
            title = f"**{title}**"
        cells = [title]
        for split_metrics in (val_metrics, test_metrics):
            cells.append(format_interval(split_metrics or None, "auc", ".4f"))
            cells.append(format_interval(split_metrics.get("delta_vs_baseline"), "auc_delta", "+.4f"))
        cells.append(f"[CSV](predictions/{name}.csv)" if name in validation else "—")
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "Опубликованный авторами baseline получил 0.7381 [0.643, 0.836] на `val` и "
        "0.7304 [0.635, 0.785] на `test`. [Результаты релиза](https://github.com/Danil482/lab2_dataset#baseline)",
        "",
        "## Выборки",
        "",
        "| Часть | Людей | Записей (человек, кампания) | Ответов | Доля ответов | Accuracy прогноза «ответа не будет» |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for split in ("train", "val", "test"):
        part = counts[split]
        rate = part["replies"] / part["pairs"]
        lines.append(
            f"| {split} | {part['people']:,} | {part['pairs']:,} | {part['replies']:,} | {rate:.2%} | {1 - rate:.2%} |"
        )

    if metrics is None:
        lines.extend(["", "В таблице приведены размеры выборок по документации релиза."])
    else:
        lines.extend([
            "",
            f"В AUC учтено {validation['baseline']['campaigns']} кампаний на `val` "
            f"и {test['baseline']['campaigns']} на `test`.",
            "",
            "[Метрики и версии библиотек в JSON](metrics.json) · [Прогнозы выбранной модели](predictions/solution.csv)",
        ])
        if (out / "learning_curves.csv").is_file():
            lines.extend([
                "",
                "[Все попытки поиска](trials.csv) · [Точки и перцентили кривых](learning_curves.csv)",
                "",
                "[ROC-AUC](plots/roc_auc.png) · [AP](plots/ap.png) · [F1](plots/f1.png) · "
                "[Доля ответов](plots/reply_rate.png) · [Accuracy](plots/accuracy.png)",
            ])
    out.mkdir(parents=True, exist_ok=True)
    write_metrics_csv(out / "metrics.csv", selected, {"val": validation, "test": test},
                      metrics.get("configurations", {}) if metrics else {})
    write_budget_csv(out / "budget_metrics.csv", metrics.get("budget_analysis", []) if metrics else [])
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
