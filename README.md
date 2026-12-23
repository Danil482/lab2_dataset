**Test within-campaign AUC 0.7825** `[0.7110, 0.8342]` for the locked v3 four-model ensemble (`results/predictions/model_v3_final.csv`), against **0.7304** for the published baseline and **0.7441** for the same-run reproduced baseline (+0.0384 paired difference, 95% CI `[-0.0037, +0.0919]`, `P(diff > 0) = 0.958`). On validation, the locked ensemble scored **0.7916** `[0.7128, 0.8699]` against **0.7394** for the baseline.

# Kairos Outreach · Mikhail Onyanov

The task is to rank recipients of the same outreach campaign by their likelihood of replying within 60 days of first contact. The release contains 27,495 person–campaign pairs across 85 campaigns, with 647 replies (train: 22,129 pairs / 514 replies; val: 2,639 / 59; test: 2,727 / 74). [Dataset and rules of use](https://github.com/Danil482/lab2_dataset/blob/main/README.md) · [Two-slide summary](slides/outreach_solution.pptx) · [v3 experiment log](colab/v3_results.json)

## Results

Each score is the pooled within-campaign AUC over `(replier, non-replier)` comparisons inside each campaign. Brackets show 95% intervals from 1,000 campaign bootstrap resamples (`seed=42`).

| Model | Artifact | Person 5-fold OOF | Campaign 5-fold LCO | Validation | Test |
|---|---|---:|---:|---:|---:|
| Published baseline | upstream README | — | — | 0.7381 [0.643, 0.836] | 0.7304 [0.635, 0.785] |
| Reproduced baseline (`baseline.py`) | same Colab env | 0.6733 [0.6271, 0.7040] | 0.7433 [0.7006, 0.7816] | 0.7394 [0.6434, 0.8401] | 0.7441 [0.6467, 0.7978] |
| v1 HistGB (63 features) | [model_final.csv](results/predictions/model_final.csv) · [results.json](colab/results.json) | 0.7461 [0.6731, 0.7855] | 0.7776 [0.7310, 0.8265] | 0.7530 [0.6919, 0.7978] | 0.7339 [0.6548, 0.7910] |
| v2 Shallow HistGB + pairwise blend (63 features) | [refine_cv_results.json](colab/refine_cv_results.json) | 0.7465 [0.6970, 0.7792] | 0.7645 [0.7202, 0.8045] | 0.7589 [0.6824, 0.8175] | Unmeasured |
| **v3 Locked 4-model ensemble (276 features)** | **[model_v3_final.csv](results/predictions/model_v3_final.csv)** · **[v3_results.json](colab/v3_results.json)** | **0.7910 [0.7222, 0.8240]** | **0.8002 [0.7459, 0.8383]** | **0.7916 [0.7128, 0.8699]** | **0.7825 [0.7110, 0.8342]** |

### Paired campaign bootstrap differences (v3 locked ensemble)

| Comparison | Split | Delta AUC | 95% paired CI | P(delta > 0) |
|---|---|---:|---|---:|
| v3 vs reproduced baseline | Train OOF (83 campaigns) | +0.1177 | [+0.0794, +0.1446] | 1.000 |
| v3 vs v1 HistGB | Train OOF (83 campaigns) | +0.0450 | [+0.0285, +0.0679] | 1.000 |
| v3 vs v2 blend | Train OOF (83 campaigns) | +0.0445 | [+0.0175, +0.0679] | 1.000 |
| v3 vs reproduced baseline | Validation (34 campaigns) | +0.0522 | [-0.0099, +0.1208] | 0.949 |
| v3 vs v1 HistGB | Validation (34 campaigns) | +0.0386 | [-0.0258, +0.1095] | 0.873 |
| v3 vs reproduced baseline | Test (38 campaigns, 74 replies) | +0.0384 | [-0.0037, +0.0919] | 0.958 |
| v3 vs v1 HistGB | Test (38 campaigns, 74 replies) | +0.0486 | [-0.0172, +0.1314] | 0.922 |

**Evaluation discipline and caveats.** All v3 feature selection, hyperparameter choices, and blend weights were chosen exclusively on 5-fold `GroupKFold` by `person` inside `train` (exact fold indices saved to Drive) and locked before scoring `val` or `test`. The v3 ensemble improved all 5/5 person folds (`0.7689, 0.8049, 0.8023, 0.7957, 0.8215`; mean fold `0.7987`) and reached `0.8002` on 5-fold leave-campaign-group-out CV. Because `test` was previously evaluated once for the earlier v1 model, it is no longer a fresh unseen split; the locked v3 model was evaluated on `test` once without any post-test iteration. With 74 test replies across 38 contributing campaigns, the 95% paired test interval still slightly crosses zero (`-0.0037`), so the primary statistical proof rests on grouped train CV (`+0.0450 [+0.0285, +0.0679]`, `P = 1.000`) confirmed by closely matching `val` (`0.7916`) and `test` (`0.7825`).

## Key Diagnostic Findings & Model Design

Stage 1 error decomposition of the v1 model revealed three structural bottlenecks:
1. **Campaign-intercept overfitting under unweighted log-loss:** standard binary log-loss lets trees learn campaign-level base rates, causing cross-fold calibration shifts (explaining why baseline person-OOF was `0.6733` vs `0.7433` on LCO and `0.7441` on test) and under-weighting smaller campaigns (`0.643` AUC on the 73 non-top-10 campaigns vs `0.813` on top 5).
2. **Channel & profile regime shifts:** features have different signs/strengths across channels—v1 ranked `email` at `0.761`, `linkedin_invite` at `0.574`, and inverted `linkedin_message` at `0.447`.
3. **Broken template overlap in v1:** `solution/features_ext.py` looked for `text`/`template` keys in `campaigns/*.json`, whereas the actual schema uses `subject_template` and `body_template`, leaving `msg_template_overlap` 100% `NaN`.

### Locked v3 architecture (`blend_C2_G10_with_prof2_35h_35l_15r_15p`)

- **Features (276 numeric columns, zero release text in outputs or git):**
  - `official` (63): baseline profile/lead/post stats, contact frequency, posting activity (windows anchored to the latest observed pre-contact post because contact timestamps are unavailable), and initial 16 within-campaign percentiles/z-scores.
  - `rel2` (51): expanded within-campaign percentiles, z-scores, and mean differences for contact frequency (`lead_campaigns_per_person`), posting recency/volume, own-post share, reactions, skills, positions, title/profile presence, and email kind.
  - `graph` (49): unlabeled person–campaign bipartite graph numeric context (no person ID, no labels of other contacts)—co-campaign overlap (`sum`, `mean`, `max`, Jaccard) between a person's other campaigns and the current campaign, multi-campaign channel/title/industry consistency, campaign-size contrast, within-campaign segment shares, and their within-campaign relative ranks.
  - `prof2` (59): additional structured profile and pre-contact post fields from `authors/*.json` and `posts/*.json` (LinkedIn Creator flag, career years, current tenure, company headcount range, followers per position, comment-to-reaction discussion ratio, mention shares, profile–lead title/geo/industry overlap) plus within-campaign relative versions. No Lab 1 posts are used.
  - `inter` (54): explicit interactions of core within-campaign signals with `first_channel` (`email`, `linkedin_invite`, `linkedin_message`) and `has_profile`, plus nested within-`(campaign, channel)` and within-`(campaign, has_profile)` percentiles.
- **Objective alignment (`campaign_twos_weights`):** weighting each training campaign's positives by `n_c - pos_c` and negatives by `pos_c` balances every campaign to 50/50 (eliminating campaign-intercept memorization) and sets each campaign's total loss weight proportional to `pos_c * neg_c` (matching pooled within-campaign AUC).
- **Four-component ensemble (fixed weights, per-split z-score standardization):**
  - `35%` **HistGB-twos-A** (3-seed bag: `42, 1042, 2042`; `max_iter=250`, `lr=0.025`, `max_leaf_nodes=7`, `min_samples_leaf=80`, `l2=8.0`, `max_features=0.7`, twos-weighted; OOF `0.7888`).
  - `35%` **LightGBM-twos-B** (3-seed bag; `n_estimators=400`, `lr=0.02`, `num_leaves=6`, `min_child_samples=100`, `subsample=0.75`, `colsample_bytree=0.4`, `reg_alpha=2.0`, `reg_lambda=25.0`, twos-weighted; OOF `0.7877`, LCO `0.7990`).
  - `15%` **HistGB-reg-B** (3-seed bag; unweighted, `max_iter=300`, `lr=0.02`, `max_leaf_nodes=10`, `min_samples_leaf=100`, `l2=10.0`, `max_features=0.6`; OOF `0.7800`, mean fold `0.7987`).
  - `15%` **Pairwise linear ranker** (`LogisticRegression(C=0.002, fit_intercept=False)` trained on sampled within-campaign `(replier - non-replier)` differences over fold-fitted empirical CDF + hinge + missingness features; OOF `0.7627`).

**Transductive vs. inductive scope disclosure.** Campaign-relative statistics (`rel`, `rel2`, `inter`) and unlabeled bipartite graph features (`graph`) are computed over the unlabeled release lists (`pairs.csv`, no labels). This matches a batch campaign-scoring scenario where the full unlabeled campaign recipient list and unlabeled multi-campaign platform outreach history are known at launch. A strict inductive sanity check fitting overlap and relative parameters on fold-training people only (on a compact 60-feature subset) scored `0.7527` OOF vs `0.7461` for v1; full-release unlabeled campaign context accounts for the remaining lift and requires unlabeled campaign lists at inference time.

## Ablation

### v3 feature groups (5-fold person OOF, regularized `hist_reg_a` vs v1 `0.7461`)

| Feature trial | Features | OOF AUC | Delta vs v1 | Paired P(>0) | Retained |
|---|---:|---:|---:|---:|:---:|
| `G0`: v1 official features (`hist_orig`) | 63 | 0.7461 | — | — | Base |
| `G1`: `G0` + expanded relative (`rel2`) | 114 | 0.7681 | +0.0220 | 0.99 | Yes |
| `G2`: `G0` + person–campaign graph (`graph`) | 112 | 0.7746 | +0.0285 | 0.99 | Yes |
| `G3`: `G0` + extra profile/post (`prof2`, unweighted) | 122 | 0.7235 | -0.0226 | 0.05 | Only with twos weights* |
| `G4`: `G0` + channel & profile interactions (`inter`) | 117 | 0.7755 | +0.0294 | 1.00 | Yes |
| `G5`: `G0` + campaign-level context (`campctx`) | 71 | 0.7444 | -0.0017 | 0.50 | No |
| `G6`: `G0` + template-stripped residual & TF-IDF (`pers_core`) | 70 | 0.7421 | -0.0040 | 0.41 | No |
| `G7`: `G0` + campaign-relative E5 cosine (`pers_e5rel`) | 75 | 0.7444 | -0.0016 | 0.41 | No |
| `G8`: `G0` + `rel2` + `graph` | 163 | 0.7745 | +0.0285 | 1.00 | Yes |
| `G10` (`C2`): `G0` + `rel2` + `graph` + `prof2` + `inter` | 276 | 0.7784 | +0.0323 | 1.00 | Yes |

\*`prof2` hurt unweighted HistGB when added alone (`-0.0226`) due to campaign-confounded profile distributions, but under campaign-twos weighting (`hist_twos_a`) it lifted `C1` (`off+rel2+graph+inter`, `0.7814`) to `C2` (`0.7883`, +0.0068), driven by discussion ratio (`comments/reactions`), followers per position, and career tenure.

### Model families & ensemble progression on `C2` (276 features)

| Model on `C2` | Person 5-fold OOF | Mean Fold | Campaign 5-fold LCO | Delta vs v1 |
|---|---:|---:|---:|---:|
| `hist_orig` (unregularized, unweighted) | 0.7647 | 0.7920 | — | +0.0187 |
| `hist_reg_b` (regularized, unweighted, 3-seed) | 0.7800 | 0.7987 | 0.7918 | +0.0340 |
| `lgbm_xendcg` (listwise ranker) | 0.6744 | 0.6824 | — | -0.0717 |
| `pairwise_c002` (CDF + pairwise logistic) | 0.7627 | 0.7738 | 0.7736 | +0.0166 |
| `lgbm_twos_b` (twos-weighted LGBM, 3-seed) | 0.7877 | 0.7943 | 0.7990 | +0.0416 |
| `hist_twos_a` (twos-weighted HistGB, 3-seed) | 0.7888 | 0.7936 | 0.7919 | +0.0427 |
| **4-model ensemble (35/35/15/15)** | **0.7910** | **0.7987** | **0.8002** | **+0.0450** |

### OOF error reduction across subgroups (v1 HistGB → v3 ensemble)

- **By campaign size:** top-5 campaigns `0.813 → 0.842` (+0.029); rank 6–10 `0.711 → 0.782` (+0.071); other 73 campaigns `0.643 → 0.702` (+0.059).
- **By channel:** `email` `0.761 → 0.810` (+0.049); `linkedin_message` `0.447 → 0.510` (+0.063); `linkedin_invite` `0.574 → 0.602` (+0.028).
- **By profile presence:** `has_profile=1` `0.743 → 0.793` (+0.050); `has_profile=0` `0.661 → 0.697` (+0.036).

**What did not help:** campaign-level summary scalars (`campctx`, `-0.0017`), listwise `rank_xendcg` (`0.6744`) and `lambdarank` (`0.6837`), global E5 PCA (`0.7134`) / ridge+kNN (`0.7381`) / raw & relative E5 cosine (`0.7365` / `0.7444`), and template-stripped personalized-fragment TF-IDF (`pers_core`, only 1,430 / 27,495 pairs = 5.2% have non-template residual text; `-0.0040` on `G0`, `-0.0014` on `G10__hist_twos`).

## How to run

To verify the submitted v3 predictions (`results/predictions/model_v3_final.csv`, 5,366 rows covering all `val` and `test` pairs), install the requirements, unpack the authorized course release into `data/`, and run both modes of `evaluate.py`:

```bash
pip install -r requirements.txt
python evaluate.py --predictions results/predictions/model_v3_final.csv
python evaluate.py --predictions results/predictions/model_v3_final.csv --split val
```

Verified Colab `evaluate.py` outputs:
- `val: 2,639 pairs, 59 replies, 34 campaigns ... AUC inside a campaign  0.7916  [0.7128, 0.8699]`
- `test: 2,727 pairs, 74 replies, 38 campaigns ... AUC inside a campaign  0.7825  [0.7110, 0.8342]`

To reproduce the full Colab pipeline on branch `onyanov_mn` (with Colab secret `LAB2_PW` enabled only for `setup.ipynb`; cached tables live in `MyDrive/lab2_work/` and v3 outputs in `MyDrive/lab2_work/v3/`):

| Order | Notebook | Runtime and output |
|---|---|---|
| 1 | [setup.ipynb](colab/setup.ipynb) | CPU. Copies the three core archives on Drive, verifies SHA-256 and release integrity, caches `light.tar`, reproduces baseline. |
| 2a | [features.ipynb](colab/features.ipynb) | CPU. Builds v1 `features.parquet` (63 official + 12 message columns). |
| 2b | [embed.ipynb](colab/embed.ipynb) | GPU. Computes multilingual E5 embeddings and cosine cache (used in ablations; not required for final v3 model). |
| 3 | [model.ipynb](colab/model.ipynb) / [final.ipynb](colab/final.ipynb) / [refine.ipynb](colab/refine.ipynb) | CPU. Reproduces v1 (`0.7339` test) and v2 (`0.7589` val) baselines. |
| 4 | [v3_diag.ipynb](colab/v3_diag.ipynb) | CPU. Runs Stage 1 diagnostics, fold lock, error decomposition, and template schema audit. |
| 5 | [v3_final.ipynb](colab/v3_final.ipynb) | CPU. Runs `solution.v3_features`, `solution.v3_experiments`, `solution.v3_round2`, and `solution.v3_final` to lock and score `model_v3_final.csv`. |

[Final v3 predictions](results/predictions/model_v3_final.csv) · [Earlier v1 predictions](results/predictions/model_final.csv) · [v3 results JSON](colab/v3_results.json)
