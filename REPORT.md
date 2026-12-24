# Kairos Outreach · Andrey Alekhin

## Result

Campaign-relative numeric features improved validation AUC from 0.7377 to 0.7752. Adding split-local, unlabeled campaign-audience overlap features reached 0.7672 validation AUC and 0.7359 person-grouped train OOF AUC. A fine-grid rank blend selected on validation reached 0.7876 validation AUC and 0.7666 test AUC.

![Validation and test AUC comparison](reports/auc_comparison.svg)

| Model | Person-grouped train OOF | Validation AUC | Test AUC | 95% test interval |
| --- | ---: | ---: | ---: | ---: |
| Published baseline | — | 0.7381 | 0.7304 | 0.6350–0.7850 |
| Reproduced baseline | 0.6904 | 0.7377 | 0.7304 | 0.6347–0.7854 |
| Baseline plus campaign-relative features | 0.7060 | **0.7752** | 0.7371 | 0.6234–0.7970 |
| Baseline plus relative and audience-overlap features | **0.7359** | 0.7672 | **0.7656** | 0.6403–0.8285 |
| Coarse-grid rank blend | 0.7268 | 0.7848 | 0.7636 | 0.6336–0.8299 |
| Fine-grid rank blend | **0.7311** | **0.7876** | **0.7666** | 0.6419–0.8305 |

Train OOF scores use four folds grouped by person. Their intervals bootstrap campaigns. Validation contains 2,639 pairs, 59 replies and 34 counted campaigns. Test contains 2,727 pairs, 74 replies and 38 counted campaigns. Test intervals use the repository's 1,000-draw campaign bootstrap.

## Approach

The numeric baseline is extended with two feature groups.

- **Campaign-relative features** convert each existing numeric feature into a percentile rank and a clipped z-score among recipients in the same campaign and split. This lets the model compare seniority, audience size, profile completeness and engagement in the context of recipients contacted by that campaign.
- **Audience-overlap features** use the person-by-campaign membership graph within each split. For each recipient, they describe how many other campaigns they appear in and how strongly those campaigns overlap with the focal campaign by shared audience count, Jaccard overlap and cosine similarity.

The numeric feature groups are passed to regularized histogram gradient boosting classifiers. A campaign-wise pairwise model was also evaluated and performed below the boosted candidates on validation. The final blend combines campaign-wise percentile ranks from the baseline, relative and graph models. A 0.05-step grid selected weights of 0.10, 0.35 and 0.55 respectively. Person-grouped OOF AUC for that blend was 0.7311, compared with 0.7268 for the earlier 0.50 relative / 0.50 graph blend.

## Validation and leakage controls

- Model fitting uses train labels only. The fixed person-level split is checked before fitting.
- Campaign-relative statistics are grouped by both split and campaign, so validation and test covariate distributions do not enter train features.
- Graph features use unlabeled campaign memberships from the same split. A person's campaign memberships do not cross train, validation and test.
- Four-fold train diagnostics keep every person's rows in one fold. Validation selects the blend weights. Test labels are read by the evaluator after predictions are written.
- A regression test verifies that pairwise training uses global train row indices, opposite labels and a shared campaign.

The audience graph is transductive within each split. It uses all known memberships in that split, including other campaigns for the recipient. Campaign dates are hidden, so some memberships may occur after the focal outreach or may be related to an earlier reply. This is an archive-ranking experiment, not a time-safe deployment estimate.

The profile snapshot was collected in 2026 and can postdate outreach. This is another temporal limitation of the supplied data.

The test split had been inspected during earlier experiments before this model was completed. The reported test AUC is therefore an exploratory benchmark result, not a fully untouched final estimate. The previously reported 0.9174 result came from a faulty pair-index mapping and is invalid.

## Reproduction

Run from the repository root with the release unpacked into `data/` and the existing dependencies installed.

```bash
python -m unittest solution.tests.test_pair_indices -v
python -m solution.advanced --data data
python evaluate.py --data data --split val --predictions results/predictions/advanced_blend_val.csv
python evaluate.py --data data --split test --predictions results/predictions/advanced_blend_test.csv
```

The PR includes the final validation and test score files. Baseline-only and component predictions, cached features, model weights and private release data remain local.

The core media archive was not extracted in this workspace because it requires about 31.8 GB of additional space. The models do not use media. The full release integrity check is still outstanding.

## Artifacts

- `solution/advanced.py` — campaign-relative features, audience overlap, person-grouped CV, validation selection and prediction export.
- `solution/predict.py` — corrected text and numeric baseline pipeline.
- `solution/tests/test_pair_indices.py` — regression test for campaign-pair row mapping.
- `reports/auc_comparison.svg` — validation and test chart.
- `results/predictions/advanced_blend_val.csv` and `advanced_blend_test.csv` — final validation and test scores submitted with this PR.
