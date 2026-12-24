# Predicting who replies to an outreach campaign

The [Lab 2 report](report.docx) describes R4 and the G2 adjustment for membership in other campaigns. This repository reproduces the final comparison. It does not require previously trained models or saved predictions.

| Within-campaign AUC | Validation | Test |
| --- | ---: | ---: |
| Baseline in the same environment | 0.7394 | 0.7441 |
| R4 | 0.7917 | 0.7676 |
| R4 + G2 | 0.8349 | 0.8169 |

G2 uses all recorded campaign memberships for the recipient, without their reply labels. Some memberships may have become known after the first message. Use R4 as the comparison when the other memberships are unavailable at prediction time. Earlier test scores were known before the graph experiment.

## Environment and data

We used Python 3.10.20 on an Apple M3 Pro with 36 GB of memory. Follow the [dataset instructions](README.md#get-the-data) and unpack `lab2_core` so that `data/pairs.csv` is present. The video archive is unnecessary. Run the commands from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-e5.txt
hf download intfloat/multilingual-e5-small \
  model.safetensors config.json tokenizer.json tokenizer_config.json \
  special_tokens_map.json sentencepiece.bpe.model \
  --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 \
  --local-dir results/e5/model
```

## Encode the profiles

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python encode_profiles.py --device mps
python encode_profiles.py --device mps --test-profiles-only
```

The first command that runs the encoder prepares training and validation profiles. The second prepares test profiles. Each writes `embeddings.npz` and `skills.npz` under `results/round3/profile/` or `results/round3/profile_test/`. With all four files from the same release and model revision, install only `requirements-lock.txt` and skip the model download and encoding. The encoder also accepts `--device cpu` or `--device cuda`. Numerical differences may change close rankings.

## Train and evaluate

```bash
python reproduce_g2.py
python evaluate.py --split val --predictions results/g2/G2_val.csv
python evaluate.py --split test --predictions results/g2/G2_test.csv
python compare_g2.py
python baseline.py
```

Training runs on the CPU. R4 uses the baseline features, job roles, profile vectors, group reply rates and endorsements. G2 fits one correction using out-of-fold R4 predictions from three folds grouped by person (seed 2411, L2 penalty 1). The training script masks validation and test labels before building features.

The four prediction files in `results/g2/` are `R4_val.csv`, `G2_val.csv`, `R4_test.csv` and `G2_test.csv`. The comparison script reads these predictions and writes `scores.csv` and `slices.csv` in the same directory. It estimates the interval for the AUC difference using 5,000 paired campaign bootstrap samples (seed 42). The original evaluator reports a separate interval for a single model. The baseline script prints both scores and writes its predictions to `results/predictions/baseline.csv`.
