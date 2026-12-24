# Kairos Outreach · direct_independent

Use Python 3.11. Unpack the core release into data/ and run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m kairos_outreach.check --data data
python direct_independent.py --data data
python evaluate.py --split val --predictions results/predictions/direct_independent.csv
python evaluate.py --split test --predictions results/predictions/direct_independent.csv
```

Alternatively, run solution.ipynb with the same environment. The first run downloads the pinned intfloat/multilingual-e5-small snapshot unless supplied in results/e5/. Features are cached in results/cache/. The reference run used an RTX 3090 with CUDA. CPU results may differ slightly.

The CSV contains 5,366 unique validation and test pairs. Keep data, caches and predictions private.
