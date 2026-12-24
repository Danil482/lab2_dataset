# Kairos Outreach · Lab 2

[Report (PDF)](../report.pdf)

I combined six ranking models with text and image matching, then adjusted the scores using personalized PageRank.

| Within-campaign AUC | Validation | Test |
| --- | ---: | ---: |
| Course baseline | 0.7377 | 0.7304 |
| Final model | **0.8028** | **0.7516** |

<details>
<summary>Reproduce the results</summary>

Run from the repository root with the core dataset in `data/`. Tested on macOS ARM64 with Python 3.14. No videos required.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r submission/requirements.txt
export LOKY_MAX_CPU_COUNT=8 OMP_NUM_THREADS=3
python -m kairos_outreach.check
python -m submission.download
python -m submission.encode
python -m submission.prepare_v2
python -m submission.prepare_v2 --blind
python -m submission.bge3
python -m submission.clip4
python -m submission.pages
python -m submission.predict
python -m submission.predict --blind
python evaluate.py --split val --predictions results/submission/val.csv
python evaluate.py --split test --predictions results/submission/test.csv
```

</details>
