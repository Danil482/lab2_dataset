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
    rows += ["", f"Adding the text features to CatBoost changed validation AUC by **{change:+.4f}**. "
             f"The highest validation score selected **{winner}**.",
             "", "### Held-out result", "",
             f"The selected model scored **{interval(metrics['test'])}** on test across "
             f"{metrics['test']['campaigns']} contributing campaigns. The reproduced baseline scored "
             f"{interval(metrics['reference_test'])}. The observed difference is **{delta:+.4f}** AUC.",
             "", "This comparison is descriptive. The intervals refer to individual scores and do not test the difference."]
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

The [published baseline](UPSTREAM_README.md) scores **0.7381** on validation and **0.7304** on test. The official evaluator uses 1,000 campaign bootstrap draws for its 95% intervals.""")
    markdown("""## Controlled comparisons

1. **baseline** uses the supplied histogram gradient booster on lead fields, profile counts and post statistics.
2. **numeric** trains CatBoost on exactly those columns. This separates the change in learner from the effect of adding text.
3. **matched** keeps CatBoost fixed and adds TF-IDF cosine similarity between the planned sequence and each of three fields (role and industry, profile, own posts). Word counts and punctuation frequencies capture writing style. Each plan includes every scheduled step, so the model cannot infer a reply from where sending stopped.
4. **language** uses balanced logistic regression on the sum of the three recipient TF-IDF vectors. It omits the message and numeric metadata.
5. **blend** averages within-split, within-campaign percentile ranks with weights 75% matched and 25% language. Ranks put both outputs on the same scale.

The vectorizer uses unigrams and bigrams, sublinear term frequencies, minimum document frequency 3 and at most 40,000 terms. Each feed contributes up to eight latest original posts, capped at 1,200 characters each. Text cleaning removes pseudonym tags and URLs. Missing text maps to zero vectors. The numeric models retain the profile availability flag.""")
    markdown("## Results\n\n" + results(metrics))
    markdown("""## Limitations

Only 59 validation replies guide five candidates, so small differences can reflect the composition of the split. Campaign resampling preserves comparisons within a campaign but cannot fully account for people appearing across campaigns. The profile snapshot may postdate first contact. Lexical overlap misses synonyms and multilingual matches, and missing text can produce the same zero similarity as unrelated text. Images, PDFs and videos are outside this experiment.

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
