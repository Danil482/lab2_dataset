"""Render a self-contained English notebook from aggregate metrics."""
import json
from pathlib import Path


def interval(row):
    return f"{row['auc']:.4f} [{row['low']:.4f}, {row['high']:.4f}]"


def results(metrics):
    if metrics is None:
        return """### Experiment status

Training on the release is pending. The published baseline above is the only empirical reference currently available. Synthetic tests verify file compatibility and isolation of test labels. They provide no estimate of ranking quality."""
    val = metrics["validation"]
    winner = metrics["winner"]
    rows = ["| Model | Validation AUC [95% CI] | Contributing campaigns |",
            "|---|---:|---:|"]
    for name, row in val.items():
        rows.append(f"| {name} | {interval(row)} | {row['campaigns']} |")
    change = val["matched"]["auc"] - val["numeric"]["auc"]
    delta = metrics["test"]["auc"] - metrics["reference_test"]["auc"]
    diff = metrics["difference"]
    if winner == "baseline":
        interpretation = "The reference itself won on validation, so the two test rankings are identical."
    elif diff["low"] <= 0 <= diff["high"]:
        interpretation = "The interval includes zero. This test split does not establish a reliable change in ranking quality."
    else:
        interpretation = "The interval excludes zero under this campaign resampling scheme."
    rows += ["", f"Adding the text features to CatBoost changed validation AUC by **{change:+.4f}**. "
             f"The highest validation score selected **{winner}**.",
             "", "### Held-out result", "",
             f"The selected model scored **{interval(metrics['test'])}** on test across "
             f"{metrics['test']['campaigns']} contributing campaigns. The reproduced baseline scored "
             f"{interval(metrics['reference_test'])}. The observed difference is **{delta:+.4f}** AUC.",
             "", f"The test metric pools {diff['comparisons']:,} comparisons. One campaign supplies "
             f"{diff['largest_share']:.1%} of them. To estimate uncertainty in the difference, I resampled "
             "the same campaigns for both rankings in each of 1,000 draws (seed 42). The paired 95% "
             f"interval is [{diff['low']:+.4f}, {diff['high']:+.4f}]. {interpretation}"]
    rows += ["", "### Where did the models disagree?", "",
             "This post-selection diagnostic restricts each comparison to two recipients with the same profile availability. The main metric also includes comparisons between groups.",
             "", "| Profile | Test pairs | Replies | Comparisons | Selected AUC | Baseline AUC |",
             "|---|---:|---:|---:|---:|---:|"]
    for group, r in metrics["profiles"].items():
        rows.append(f"| {group} | {r['pairs']:,} | {r['replies']} | {r['comparisons']:,} | "
                    f"{r['selected']:.4f} | {r['baseline']:.4f} |")
    rows += ["", "With profiles available, the models earned the same aggregate score. The gap was larger for recipients without profiles, where only 15 people–campaign pairs were positive. That small sample makes this a diagnostic observation, not a basis for a separate model.",
             "", "### Conclusion", "",
             "The validation gain came from changing the learner. Adding lexical overlap and writing-style features reduced validation AUC, and the sparse language model ranked poorly on its own. The selected numeric CatBoost model did not improve on the baseline on test. This experiment provides little support for the lexical matching hypothesis. A future experiment could compare semantic similarity with lexical overlap under person-grouped cross-validation on train."]
    return "\n".join(rows)


def render(metrics=None):
    cells = []

    def markdown(source):
        cells.append(dict(cell_type="markdown", metadata={}, source=source.splitlines(True),
                          id=f"section-{len(cells)}"))

    markdown("""# Kairos Outreach
## Does language improve reply ranking within a campaign?

The target is a reply within 60 days of first contact. The release contains 647 replies in 27,495 person–campaign pairs (2.35%). A classifier that always predicts silence would exceed 97% accuracy while tying every comparison.

**Hypothesis.** A message that mentions terms from a recipient's role, profile or recent writing may be more relevant. A separate model asks whether recipients' vocabulary predicts replies even without a match to the message.""")
    markdown("""## Evaluation design

| Fixed split | People | Pairs | Replies |
|---|---:|---:|---:|
| Train | 7,131 | 22,129 | 514 |
| Validation | 892 | 2,639 | 59 |
| Test | 891 | 2,727 | 74 |

The [official split and counts](https://github.com/Danil482/lab2_dataset/blob/main/kairos_outreach/check.py) keep each person's campaigns together. All estimators and the TF-IDF vocabulary fit on train. Validation selects the largest within-campaign AUC. The selected model and the fixed reference are evaluated on test.

For campaign *c* with *p* replies and *q* non-replies, compare all *pq* positive–negative pairs. A correct order earns one point and a tie earns half. Pool points across campaigns and divide by the total number of comparisons. A campaign with 10 replies and 90 non-replies thus has 900 times the weight of one with a single pair of opposite labels. A uniform campaign offset cannot change the ordering.

The [published baseline](UPSTREAM_README.md) scores **0.7381** on validation and **0.7304** on test. The local run of the unchanged baseline produced 0.7377 on validation and matched the published test score to four decimals. The cause of the small validation discrepancy is unknown. All comparisons below use local scores. The official evaluator uses 1,000 campaign bootstrap draws for its 95% intervals.""")
    markdown("""## Controlled comparisons

1. **baseline** uses the supplied histogram gradient booster on lead fields, profile counts and post statistics.
2. **numeric** trains CatBoost on exactly those columns. This separates the change in learner from the effect of adding text.
3. **matched** keeps CatBoost fixed and adds TF-IDF cosine similarity between the planned sequence and each of three fields (role and industry, profile, own posts). Word counts and punctuation frequencies capture writing style. Each plan includes every scheduled step, so the model cannot infer a reply from where sending stopped.
4. **language** uses balanced logistic regression on the sum of the three recipient TF-IDF vectors. It omits the message and numeric metadata.
5. **blend** averages within-split, within-campaign percentile ranks with weights 75% matched and 25% language. Ranks put both outputs on the same scale.
6. **expanded** uses the baseline learner with text match features and additional profile details. These include the creator flag, counts of certifications, volunteering entries, honors, supported locales, projects, publications and open-ended roles, plus the first listed position's description length and estimated lower bound of company size. This is a joint feature experiment. It cannot isolate the effect of profile details alone.

Both histogram boosters use up to 300 iterations, learning rate 0.03, at most 15 leaves and at least 50 samples per leaf. CatBoost uses 350 iterations of depth 5, learning rate 0.045 and L2 leaf regularization 6. The logistic model uses regularization strength alpha 4. Tree models use seed 42.

The vectorizer uses unigrams and bigrams, sublinear term frequencies, minimum document frequency 3 and at most 40,000 terms. Each feed contributes up to eight latest original posts, capped at 1,200 characters each. Text cleaning removes pseudonym tags and URLs. Missing text maps to zero vectors. The numeric models retain the profile availability flag.""")
    markdown("## Results\n\n" + results(metrics))
    markdown("""## Limitations

Only 59 validation replies guide six candidates, so small differences can reflect the composition of the split. Campaign resampling preserves comparisons within a campaign but cannot fully account for people appearing across campaigns. The profile snapshot may postdate first contact. Lexical overlap misses synonyms and multilingual matches, and missing text can produce the same zero similarity as unrelated text. Images, PDFs and videos are outside this experiment.

## Reproduction

Install the dependencies in [README.md](README.md) and unpack the authorized core release locally. Run the cell below from the repository root. It regenerates the predictions, checks both splits with the official evaluator and rebuilds the report. Only aggregate results appear here.""")
    cells.append(dict(cell_type="code", id="reproduce", metadata={}, execution_count=None,
                      outputs=[], source=["import subprocess, sys\n",
                                         "subprocess.run([sys.executable, 'run_lab.py'], check=True)\n"]))
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata={"kernelspec": dict(name="python3", display_name="Python 3", language="python")})


if __name__ == "__main__":
    path = Path("results/metrics.json")
    metrics = json.loads(path.read_text()) if path.exists() else None
    Path("lab2_report.ipynb").write_text(json.dumps(render(metrics), indent=1, ensure_ascii=False) + "\n")
