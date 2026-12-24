# Lab 2: outreach reply ranking

Author: Redkin Danil. Models use the official person-disjoint split and pooled
within-campaign AUC. Training and preprocessing use train; selection uses validation.

## Reproduce

Use Python 3.13 and the existing unpacked dataset:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-lab2.lock.txt
DATA='/Volumes/DEXP W500C/social media course/lab_2/data'

.venv/bin/python -m kairos_outreach.check --data "$DATA"
.venv/bin/python baseline.py --data "$DATA"
.venv/bin/python -m unittest lab2.test_protocol
.venv/bin/python -m lab2.experiment --data "$DATA" --stage tabular
.venv/bin/python -m lab2.experiment --data "$DATA" --stage text
```

MiniLM runs locally. Reuse an existing pinned snapshot or download only its weights:

```bash
.venv/bin/python -m lab2.download_model
.venv/bin/python -m lab2.embed --data "$DATA" --device mps \
  --model-dir results/lab2/encoder/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
.venv/bin/python -m lab2.experiment --data "$DATA" --stage embedding
.venv/bin/python -m lab2.experiment --data "$DATA" --stage select
.venv/bin/python -m lab2.finalize --data "$DATA"
```

Use `--device cpu` without MPS. Selection compares 16 models and ten ensembles, then
freezes before test. Completed runs reject retraining/reselection; use a fresh clone
for a new study. Fitted models, embeddings and logs remain in ignored `results/`.

After the initial test, a follow-up screened ten HGB configurations using three
person-disjoint train folds. The top three did not improve validation, so the original
model was retained without another test evaluation. Reproduce this comparison with:

```bash
for stage in cv validate export; do
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m lab2.refine --data "$DATA" --stage "$stage"
done
```

`train_cv` rows pool comparisons within held-out folds and are not directly comparable
to official validation/test rows. `submission/` contains the PDF report, comparison CSV
and final test predictions. To recreate predictions without evaluating labels:

```bash
.venv/bin/python -m lab2.predict --data "$DATA" --output results/lab2/recreated.csv
```
