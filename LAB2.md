# Kairos Outreach · Maria Sushcheva

[Four-page report](Kairos_Report_v2.pdf) · [Executed notebook](Kairos_Outreach_v2.ipynb) · [Course instructions](README.md)

I ranked recipients by how likely they were to reply within 60 days. Each comparison is between a replier and a non-replier in the same campaign. I used the fixed split by person throughout.

| Model | Validation AUC | Test AUC |
| --- | ---: | ---: |
| Course baseline | 0.7381 | 0.7304 |
| First experiment, boosted trees with cosine similarities | 0.7455 | 0.7176 |
| Random forests with same-campaign sampling | **0.7773** | **0.7252** |

## How I chose the model

When I removed seven cosine similarities from my first model, validation AUC increased from 0.7455 to 0.7497. For the second experiment I compared nine candidates. They included BM25 and shared-term features, nearest neighbours, a linear SVM, two forests and reciprocal rank fusion. The notebook shows the complete comparison in sections 7 and 8.

I selected the model with the highest official validation AUC. It trained 16 forests on different draws of non-repliers from the same campaigns as the repliers. Rank fusion led on the three training folds, which made me cautious about the result on just 59 validation replies.

The selected model gained 147.5 comparison points in 19 test campaigns and lost 166 in 16 others. The other three campaigns tied. The resulting difference from the baseline was −0.0053 AUC with a paired 95% bootstrap interval of [−0.0514, +0.0509]. My first experiment had already used the same test split, so this second comparison is exploratory.

After selection I tested one specific assumption. With the same repliers, sample sizes, features and forest settings, drawing non-repliers from all campaigns gave 0.7793 on validation. The difference of 0.0020 is inconclusive. This extra control never entered model selection or test evaluation.

## Reproduction

I ran the study on Python 3.13.16 with NumPy 2.5.4, pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.9.1 and Matplotlib 3.11.2. Run the following in a clean Python environment from the repository root.

```bash
python -m pip install -r requirements-lab2.txt
python -m unittest -v test_study
```

The tests use synthetic examples. For a full run, follow [the official setup instructions](README.md#get-the-data) and unpack the authorised core release under `data/`. Alternatively, set `KAIROS_DATA` to its absolute path. The optional videos are unused.

```bash
python run_lab.py
```

The notebook checks the release, refits the transformations on each training fold, saves the validation decision in `results/selection.json`, generates the predictions and runs the unmodified course evaluator. The final validation-only check writes a separate file. To inspect the scores again with data in the default location, run

```bash
python evaluate.py --predictions results/predictions/submission.csv --split val
python evaluate.py --predictions results/predictions/submission.csv --split test
```

The generated CSV contains 2,639 validation scores and 2,727 test scores. It stays local along with the release, media, pair identifiers and credentials. Only aggregate outputs appear in the notebook and report.

## Files

- [features_lab.py](features_lab.py) constructs activity, profile, message, term graph and retrieval features. The vocabulary and reference frequencies use training documents only.
- [models.py](models.py) implements the model comparison, sampling, rank fusion and grouped folds.
- [experiment.py](experiment.py) records selection, exports predictions and compares campaigns with a paired bootstrap. [figures.py](figures.py) draws the notebook plots.
- [sampling_check.py](sampling_check.py) runs the validation control in section 11. [test_study.py](test_study.py) contains ten unit tests.
- [round1_metrics.csv](round1_metrics.csv) and [round1_ablation.csv](round1_ablation.csv) preserve aggregate results from the earlier experiment. The notebook reproduces the second experiment.
- [make_report.py](make_report.py) typesets the report for the reported run. After running the notebook, install ReportLab 4 and run `python make_report.py` to regenerate the PDF. The original uses Georgia and Arial on macOS, with standard PDF fonts as fallbacks.
