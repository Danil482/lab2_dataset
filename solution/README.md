# Lab 2 · Kairos Outreach

Artemiy Maslov

I ranked recipients within each campaign using a conditional choice model and the original gradient boosting baseline. The largest gain came from the overlap between campaign audiences.

| Model | Validation AUC | Test AUC | 95% test interval |
|---|---:|---:|---:|
| [Published baseline](../README.md#baseline) | 0.7381 | 0.7304 | 0.6350–0.7850 |
| Baseline in my environment | 0.7394 | 0.7441 | 0.6467–0.7978 |
| `pair` · individual contact and recipient profile | 0.7949 | 0.7558 | 0.6671–0.8150 |
| `graph` · retrospective campaign overlap and LightGBM | **0.8253** | **0.8344** | **0.7541–0.8836** |

**Which result applies?** The validation winner, `graph`, uses the other campaigns in which the same recipient appears in the supplied split. A row means the recipient was actually contacted. Dates are hidden, so some memberships may have arisen after the focal message or even depended on a reply. This creates a risk of temporal leakage. The result applies to ranking the supplied archive. Use `pair` if each recipient's other contacts must be excluded. Both variants use the supplied 2026 profile snapshot, which can also postdate outreach.

## Reproduce the results

Run from the repository root on Linux with Python 3.12. Follow the [release instructions](../README.md#get-the-data) and unpack the core archive into `data/`. Video files are optional. Keep the release, model weights, vector caches and per-pair predictions private. All generated files in the examples go under the ignored `results/` directory.

### 1. Prepare the environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r solution/encoder-requirements.txt
python -m kairos_outreach.check --data data
python -m pytest -q solution/tests
```

If you already have `results/work/embeddings.npz` from this pipeline, install [the smaller dependency set](requirements.txt) with `python -m pip install -r solution/requirements.txt` and skip step 2.

### 2. Encode the texts once

Download the public BGE-M3 weights. This command requests only model files. The encoder reads the release locally.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="BAAI/bge-m3",
    revision="5617a9f61b028005a4858fdac845db406aefb181",
    local_dir="results/bge",
    allow_patterns=[
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "sentencepiece.bpe.model", "pytorch_model.bin",
    ],
)
PY
python -m solution.encode --data data --work results/work --text-model results/bge --device cuda
```

The reference run used an NVIDIA L40, FP16, 512 tokens and batches of 48. Use `--device cpu` for local FP32 encoding. The encoder expects a fresh work directory. A complete private SQLite cache from a previous run can also be replayed with `--cache-only /path/to/bge.sqlite` in place of `--text-model results/bge --device cuda`.

[Encoding](encode.py) sorts 89,499 unique texts by length and content. The original experiment also encoded message templates and text from attached PDFs. Those inputs are kept in the same order to reproduce batching. The [recipient vectors](profiling/neighbors.py) use the title, profile and separately pooled original posts and reposts. No external inference service is required.

### 3. Fit and evaluate

```bash
for model in pair graph
do
  python -m solution.predict --data data --work results/work --model "$model" --split both || exit 1
  python evaluate.py --data data --split val --predictions "results/$model/val.csv" || exit 1
  python evaluate.py --data data --split test --predictions "results/$model/test.csv" || exit 1
done
```

The two fixed configurations are included to make the input assumption explicit. Use `--split val` for validation alone. Use `--out` to choose another output folder on repeat runs. Predictions are ranks on a common scale, with higher scores indicating more likely replies. They are uncalibrated.

With the reference vectors and environment, add `--check-reference` to the prediction command to compare CSV hashes against [reference.json](reference.json). Different hardware or library versions can change the order of near ties. I verified the two models against all four reference files after removing the 5,366 validation and test labels from the feature pipeline.

## How the ranking works

1. [Contact and profile features](profiling/features.py) include lead field availability, first channel, seniority, employment history, follower counts and post engagement. Posts come only from the outreach release. The message features use the planned sequence. The model also learns [interactions](profiling/cohorts.py) between eight components of campaign template TF-IDF and the recipient's role and company size.
2. [Conditional choice](profiling/engagement.py) scores recipients within a campaign. For each reply the loss is the log of the sum of exponentiated scores in the campaign minus the responder's score. Each response is weighted by the square root of the number of nonresponders and by `min(1, 2 / k)` for a person with `k` training replies. I average predictions from a shared model and a specialist for campaigns with up to 900 or more than 900 training pairs.
3. [Similar recipients](profiling/neighbors.py) contribute a correction when the model underestimates or overestimates responses among training recipients with similar titles or BGE-M3 vectors. [Shared skills](profiling/peer.py) add another term based on the proportion of training recipients in the campaign with at least one matching skill.
4. The `graph` variant adds [campaign membership features](profiling/list_graph.py) to the choice model and a [56-tree LightGBM correction](profiling/boost_choice.py) fitted to the simpler choice model's margins. The trees use the within-campaign softmax loss. The `pair` variant omits both additions.
5. The [final score](model.py) combines 80% of the corrected model's within-campaign midrank and 20% of the original baseline's midrank. Each rank is scaled as `(average rank − 0.5) / campaign split size`.

### What the graph measures

Of 7,131 training recipients, 3,195 occur in several campaigns. There are 387 distinct sets of campaign memberships. If 90 of 100 recipients in campaign A also occur in B, absence from B is unusual for a recipient of A. The model learns how much such a difference matters within A.

The person-by-campaign training matrix M gives the intersection counts C = MᵀM. I use conditional proportions and cosine similarities derived from C. [Interaction features](profiling/intersections.py) include separate effects for campaign pairs with at least 12 shared training recipients, counts of similar audiences with cosine above 0.45, channel combinations and missing lead fields. Population statistics use training rows only. For each held-out person, membership features use that person's own unlabeled rows in the same split. Identifiers serve as keys. Their numeric values and row order are excluded.

## Evaluation and limitations

I kept the official split by person. [Prediction](predict.py) creates a temporary copy of the pair table, blanks validation and test outcomes, and checks for recipients shared across splits. The upstream evaluator reads the original labels separately.

During development I screened variants on four five-fold partitions of train, grouping by person. Each comparison stayed inside the same campaign and held-out fold. The mean AUC rose from 0.8204 with `pair` to 0.8454 with the graph and text features and 0.8474 with the tree correction. The graph without the semantic corrections or extra trees reached 0.8212 on validation. The full model won on validation and was fixed before its test evaluation. The [selection record](selection.json) lists the shortlisted configurations. The code here reproduces the two reported fits.

Earlier experiments had already been evaluated on the same test split, and their results informed further exploration. This limits the independence of the final score. Test contains 74 replies and 3,515 eligible comparisons across 38 campaigns. The retrospective model earned 2,933 points, counting ties as half a point. Compared with `pair`, it gained 235.5 points when both people appeared in several campaigns and 54 when one did, and lost 13 when neither did. The bootstrap intervals resample campaigns and do not account for repeated model development.

Earlier exploratory API experiments used pseudonymised excerpts, campaign templates, contact attributes and aggregated training statistics. Neither submitted model uses those outputs. The submission contains code, synthetic tests and aggregate results only.
