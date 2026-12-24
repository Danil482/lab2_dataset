# Lab 2 · Kairos Outreach — Andrey Alekhin

I extended the numeric baseline with campaign-relative recipient features and unlabeled campaign-audience overlap features. A 0.05-step rank-weight search selected weights of 0.10 baseline, 0.35 relative and 0.55 graph. It reached 0.7876 validation AUC and 0.7666 test AUC, compared with 0.7848 validation and 0.7636 test for the earlier coarse-grid blend. The reproduced baseline scored 0.7377 and 0.7304.

| Model | Person-grouped train OOF | Validation AUC | Test AUC | 95% test interval |
| --- | ---: | ---: | ---: | ---: |
| Reproduced baseline | 0.6904 | 0.7377 | 0.7304 | 0.6347–0.7854 |
| Relative features | 0.7060 | 0.7752 | 0.7371 | 0.6234–0.7970 |
| Relative and audience-overlap features | 0.7359 | 0.7672 | 0.7656 | 0.6403–0.8285 |
| Coarse-grid rank blend | 0.7268 | 0.7848 | 0.7636 | 0.6336–0.8299 |
| Fine-grid rank blend | **0.7311** | **0.7876** | **0.7666** | 0.6419–0.8305 |

Relative features are grouped by split and campaign. Audience-overlap features use unlabeled memberships from the recipient's own split. Campaign dates are hidden, so the graph features may include later contacts. Test was inspected during earlier experiments, so its score is exploratory rather than a fully untouched final estimate.

The submission includes reproducible code, a pair-index regression test, aggregate results and a compact chart. See [REPORT.md](REPORT.md) for the method, limitations and commands.

```bash
python -m unittest solution.tests.test_pair_indices -v
python -m solution.advanced --data data
python evaluate.py --data data --split val --predictions results/predictions/advanced_blend_val.csv
python evaluate.py --data data --split test --predictions results/predictions/advanced_blend_test.csv
```

The final validation and test prediction CSVs are included. The private release data, caches and intermediate predictions remain excluded.
