# Kairos Outreach · Social Media Analytics Lab 2

Predict which recipients reply within 60 days, ranking them against other recipients in the same campaign. The [English report](lab2_report.ipynb) describes the hypotheses, split, evaluation and experiment status.

## Results

The official release check passed for 27,495 pairs across 85 campaigns. The fixed split keeps each person in one partition. Six candidates were compared by validation within-campaign AUC. Only the winner and the reference were scored on test.

| Model | Validation | Test |
|---|---:|---:|
| Published baseline | 0.7381 | 0.7304 |
| Locally reproduced baseline | 0.7377 | 0.7304 |
| **Numeric CatBoost** | **0.7421** | **0.7275** |
| CatBoost with lexical matching and style | 0.7273 | — |
| Histogram booster with expanded profiles and text | 0.7230 | — |
| TF-IDF logistic regression | 0.5868 | — |
| Rank blend | 0.7224 | — |

Numeric CatBoost won on validation. On test it trailed the reproduced baseline by 0.0030 AUC. The paired campaign bootstrap interval for that difference was [−0.0454, +0.0216]. The experiment did not establish an improvement. The [aggregate results](results/metrics.json) include confidence intervals and a diagnostic by profile availability.

## Reproduce

Use Python 3.12. Request access through [Kairos Outreach](https://kairos-labs.ai/outreach/), place the three original core volumes in `data/archives/` and run the commands below. The unpacker checks each SHA-256 against the [original instructions](UPSTREAM_README.md) and reads the password locally from the prompt or a git-ignored `.password` file. Skip unpacking if `data/pairs.csv` is already present. The optional video archive is unused.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lab.txt
python -m unittest discover -s tests -v
python unpack.py
python run_lab.py
```

The runner checks the release, runs the supplied baseline, fits the candidates, scores the selected predictions with the official evaluator on validation and test, and regenerates the notebook. For a course-authorized text subset, `python run_lab.py --text-only` skips the full media check. This mode requires the same pairs, people, sequences, profiles and post feeds.

| File | Purpose |
|---|---|
| [solution.py](solution.py) | Feature extraction, training, selection and aggregate metrics |
| [report.py](report.py) | Notebook generation |
| `results/metrics.json` | Local validation comparison and held-out scores |
| `results/predictions/solution.csv` | Local pair scores for both splits |

The tests use invented records. They exercise the official evaluator and check that changing test labels leaves model selection and predictions unchanged.

## Data handling

The [course code](https://github.com/Danil482/lab2_dataset) is MIT licensed. The dataset is governed by [separate restrictions](UPSTREAM_README.md#rules-of-use). Keep archives, credentials, raw records and individual scores local. Do not attempt to identify participants or senders.
