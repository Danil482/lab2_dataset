# Lab 2: Ranking recipients within outreach campaigns

**Author:** Kravchenko Timur

**Course:** Social Media Analytics, Agents & LLMs, ITMO University

The task is to rank recipients of the same campaign by their likelihood of sending
a genuine reply within 60 days. Each reply is compared with every non-reply in
that campaign. A correct ordering earns one point and a tie earns half a point.
Within-campaign AUC pools these points over all eligible comparisons. A large
mailing list can therefore influence the result much more than a small one.

## Results

| Model | Validation AUC | Test AUC | Test 95% interval |
|---|---:|---:|---:|
| [Published baseline](../../README.md#baseline) | 0.7381 | 0.7304 | 0.6350–0.7850 |
| **Submitted model** | **0.7707** | **0.7326** | 0.6252–0.7950 |

I fixed the model before evaluating it once on the test split. The official
evaluator scored all 2,727 test pairs. There were 74 replies, and 38 campaigns
had both a reply and a non-reply. The advantage over the published baseline
fell from 0.0326 on validation to 0.0022 on test. The campaign bootstrap
interval is wide, so the test result does not establish a reliable improvement.

## Reproduce the results

Run the commands below from the repository root with Python 3.13 and the
[core release](../../README.md#get-the-data) unpacked into `data/`. The video
archive is optional: the model reads the video covers included in the core release.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r solutions/kravchenko_timur/requirements.txt

python -m solutions.kravchenko_timur --data data --split val
python evaluate.py --data data --split val --predictions results/kravchenko_timur/val.csv

python -m solutions.kravchenko_timur --data data --split test
python evaluate.py --data data --split test --predictions results/kravchenko_timur/test.csv
```

Each run fits the model on `train` and writes one `pair,score` row per recipient–campaign
pair in the requested split. Higher scores indicate a higher rank. Scores are not
calibrated probabilities.

The first run downloads about 150 MB of [quantized CLIP ViT-B/32 weights and
configuration](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523).
Image encoding runs locally on CPU and takes most of the time on a cold start.
The program caches embeddings in `results/kravchenko_timur/` every 250 files.
Rerun the same command to resume. Use `--threads N` to change the default of three workers.

## Method

**Recipient features.** The model uses the first contact channel and step, the
availability of lead fields, email type, geography, industry, profile statistics
and the number of posts written by the recipient. It also measures how common
each combination of lead fields is among training recipients. For campaigns
with more than 1,000 training pairs, these frequencies come from other campaigns.
Smaller campaigns use local frequencies smoothed toward the pooled estimates.

**Ranking.** Three LightGBM models learn different aspects of the task. One
predicts binary replies, one distributes the observed reply count among the
recipients of each training campaign, and one directly compares repliers with
non-repliers. Their scores are converted to ranks within each campaign before
averaging. This allows models with different output scales to vote together.

- Below 200 training pairs, the conditional model gets a second vote in place of
  the pairwise model.
- Up to 1,000 training pairs, a TF-IDF logistic regression on job titles, profile
  descriptions and skills also votes. The ensemble averages this ranking with
  one from separate email and LinkedIn models.
- Above 1,000 training pairs, a model without frequency features reorders
  recipients within groups sharing the same contact channel, email type and
  pattern of missing lead fields. Each group keeps its original rank positions.

**Images.** The training feeds contain 51,461 distinct post images for 3,370
people. CLIP embeddings are averaged first within each post and then across
posts, normalizing after each step. This gives a ten-image post the same weight
as a single-image post. PCA reduces the feed representation to 12 components,
using one observation per training person with images.

Video features include cover brightness, contrast, edges and the number of
direct and shared videos. For campaigns with at most 1,000 training pairs,
the model also compares one cover per feed with ten fixed CLIP prompts.
Regularized conditional regressions estimate media adjustments to the normalized
ranks while controlling for the tabular features. The cover statistics receive
weights of 0.25, 0.5 and 1.0 in the three campaign size ranges above. Each
CLIP adjustment has weight 0.25. Missing media contribute zero to the
corresponding adjustment.

## Model selection

The official split keeps all pairs for a person together. Training contains
22,129 pairs and 514 replies from 409 people. To compare variants, I used
five-fold stratified cross-validation grouped by person, repeated with seeds
42, 71, 100, 123, 345, 567, 2026, 314 and 808. Each comparison was restricted
to one campaign and one held-out fold. I pooled points within each repeat
and averaged the nine AUCs. The repeats measure sensitivity to the split;
they reuse the same people.

| Development experiment | Mean training CV AUC | Validation AUC |
|---|---:|---:|
| Local run of the repository baseline | 0.7055 | 0.7377 |
| Three CatBoost models on a compact feature set | 0.7362 | **0.7760** |
| Tree and text rank ensemble | 0.7642 | 0.7531 |
| With lead frequencies and within-group reordering | 0.7740 | 0.7656 |
| With channel models and video cover features | 0.7774 | 0.7709 |
| With media weights by campaign size and CLIP on one image per feed | 0.7816 | 0.7700 |
| **Final model: CLIP on the full feed with PCA** | **0.7828** | 0.7707 |

CatBoost scored 16 more points than the final model in 3,020 validation
comparisons, but lost in all nine training repeats. With only 59 replies on validation,
I chose the more consistent ranking. Replacing one image with the full feed
improved seven of nine repeats. The gain was small: the 95% paired campaign
bootstrap interval for the AUC difference was −0.00045 to +0.00255. Neither
nested stacking nor sampling frames from the videos gave a consistent improvement.

All learned vocabularies, frequency tables, scalers and PCA projections were fit
on the training portion of each split. Posts came from the pre-contact histories
in this release. Profiles were collected in 2026, so fields such as follower
counts may differ from their values at the time of contact.
