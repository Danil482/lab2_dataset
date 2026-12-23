**Official test within-campaign AUC 0.7339** for histogram boosting, against 0.7441 for the same-run baseline. A follow-up blend scored **0.7589 on validation**. Its test AUC remains unmeasured.

# Kairos Outreach · Mikhail Onyanov

The task is to rank recipients of the same outreach campaign by their likelihood of replying within 60 days. The release contains 27,495 person–campaign pairs across 85 campaigns, with 647 replies. [Dataset and rules of use](https://github.com/Danil482/lab2_dataset/blob/main/README.md) · [Two-slide summary](slides/outreach_solution.pptx)

## Results

Each score is the pooled AUC over replier/non-replier comparisons within campaigns. Brackets give 95% intervals from 1,000 campaign bootstrap samples.

| Model | Train OOF (5 folds) | Validation | Test |
|---|---:|---:|---:|
| Published baseline | — | 0.7381 [0.643, 0.836] | 0.7304 [0.635, 0.785] |
| Baseline, this run | 0.6733 [0.6271, 0.7040] | 0.7394 [0.6434, 0.8401] | 0.7441 [0.6467, 0.7978] |
| Official histogram booster | **0.7461 [0.6731, 0.7855]** | **0.7530 [0.6919, 0.7978]** | **0.7339 [0.6548, 0.7910]** |
| Follow-up equal-weight blend | **0.7465 [0.6970, 0.7792]** | **0.7589 [0.6824, 0.8175]** | Unmeasured |

The official histogram booster gained 0.0728 AUC on grouped CV and 0.0136 on validation. Test AUC fell by 0.0102 against the same-run baseline. The test set has 74 replies and 38 contributing campaigns, so the estimate has a wide interval. The test result did not establish an improvement.

## Model

The official test model uses scikit-learn's histogram gradient boosting classifier with the baseline settings, seed 42, and 63 numeric features. The baseline contributes 36 features. Six lead features capture contact frequency, industry/country frequency, and role indicators. Five activity features describe the latest post, original-post share, and posting volume. The 30-, 90-, and 365-day windows end at the latest observed post because contact timestamps are unavailable.

Sixteen campaign-relative features express profile, audience, activity, title and planned-message measurements as within-campaign percentiles and z-scores. These statistics and lead frequencies use the unlabeled release, including held-out pairs. Profiles reflect the crawl date. Posts come from the pre-contact feed in this release.

Feature and model selection used five-fold GroupKFold inside train, with all pairs from one person kept together. Each model was scored on pooled out-of-fold predictions. The winner was refitted on train and evaluated on the fixed validation and test people.

## Ablation

Each trial adds one group to the strongest feature set retained at that point. The delta is against that retained set, in AUC points.

| Feature trial with histogram boosting | OOF AUC | Delta | Retained |
|---|---:|---:|:---:|
| Baseline | 0.6733 | — | Yes |
| Lead and contact features | 0.7239 | +0.0506 | Yes |
| Planned-message features | 0.7213 | −0.0025 | No |
| Posting activity | 0.7297 | +0.0058 | Yes |
| Campaign percentiles and z-scores | 0.7461 | +0.0164 | Yes |
| Cross-fitted lead target encodings | 0.7303 | −0.0158 | No |
| E5 message–recipient cosine similarities | 0.7365 | −0.0096 | No |
| Fold-fitted E5 PCA components | 0.7134 | −0.0327 | No |
| Cross-fitted E5 ridge and nearest-neighbor scores | 0.7381 | −0.0080 | No |

On the retained features, binary LightGBM scored 0.7379, campaign-weighted LightGBM 0.7326 and LambdaRank 0.6837. The best LambdaRank blend scored 0.7424. The final classifier uses the four retained feature groups. [All trials and confidence intervals](colab/results.json)

## Follow-up experiment

With the same 63 features and person-grouped folds, a shallower histogram booster scored 0.7403 on CV. A regularized linear ranker trained on sampled differences between repliers and non-repliers within each campaign scored 0.7333. Averaging the two decision scores with equal weights raised CV to 0.7465, a gain of 0.00049 over the official booster. The blend then scored 0.7589 on validation, a gain of 0.0060. Its predictions cover validation and test, but only validation was evaluated. [Experiment results](colab/refine_cv_results.json) · [Blend predictions](results/predictions/model_refined.csv)

## How to run

For evaluation of the submitted scores, install the requirements, unpack the authorized course release in `data/`, and run both commands from the repository root. The CSV contains one score per validation and test pair.

```bash
pip install -r requirements.txt
python evaluate.py --predictions results/predictions/model_final.csv
python evaluate.py --predictions results/predictions/model_final.csv --split val
```

For a complete Colab run, use the `onyanov_mn` branch and enable the Colab secret `LAB2_PW` for setup. Intermediate files stay in `MyDrive/lab2_work/`.

| Order | Notebook | Runtime and output |
|---|---|---|
| 1 | [setup](colab/setup.ipynb) | CPU. Copies the three core volumes on Drive, verifies checksums and release contents, caches tables and reproduces the baseline. |
| 2a | [features](colab/features.ipynb) | CPU. Builds the numeric feature table. |
| 2b | [embed](colab/embed.ipynb) | GPU. Computes multilingual E5 vectors and cosine similarities. Can run alongside features. |
| 3 | [model](colab/model.ipynb) | CPU. After both feature jobs finish, scores the ablations and records the CV winner. |
| 4 | [final](colab/final.ipynb) | CPU. Locks the selection, refits it and writes the scores and report. |

[Submitted predictions](results/predictions/model_final.csv)

To reproduce the follow-up after finishing the Colab pipeline, run this command from the repository root with `data/pairs.csv` available. It reads the feature cache and original CV result, then writes the blend scores and follow-up report to the work directory.

```bash
python -m solution.refine_cv --data data --work /content/drive/MyDrive/lab2_work
```
