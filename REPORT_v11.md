# Report

## Within-campaign AUC

| Model | 4-fold CV on train | Validation | Test |
|---|---:|---:|---:|
| Official baseline | 0.6943 | 0.7377 | 0.7304 |
| **V11** | **0.8035** | **0.7884** | **0.7593** |
| Gain over baseline | +0.1093 | +0.0507 | +0.0289 |

## Methods

- **Profile and activity features.** Compared audience size, skills, career history and pre-contact posting activity with other recipients in the same campaign.
- **Contact list features.** Learned separate adjustments per campaign for the first channel, email type, profile availability and which fields were filled in (job title, country, industry).
- **Post recency.** Measured how recent feed entries and original posts were relative to other recipients. Allowed their weights to vary by campaign.
- **TF-IDF.** Encoded profile summaries, headlines and skills separately from job history and lead-list text using unigrams and bigrams.
- **Rank blending.** Combined within-campaign ranks from two L2-regularized models, giving 75% weight to campaign softmax and 25% to pairwise logistic regression.

## What improved the score

The numeric features and softmax model together raised CV AUC from 0.6943 to 0.7804. **Campaign-specific adjustments for contact lists** gave the largest further gain. They improved all four folds, as did campaign-specific weights for post recency.

| Step added to the previous model | Change in CV AUC | Folds improved |
|---|---:|---:|
| Separate recency estimates by availability of industry data | +0.00330 | 3/4 |
| **Campaign-specific contact list adjustments** | **+0.01237** | **4/4** |
| Campaign-specific weights for post recency | +0.00361 | 4/4 |
| Profile TF-IDF | +0.00245 | 2/4 |
| Career and lead-list TF-IDF | +0.00116 | 2/4 |
| Pairwise rank blending | +0.00020 | 2/4 |

## Evaluation

Each person stayed in one fold. Vocabulary, scaling and reference statistics came only from the training portion of each fold. Validation selected the final blend. All gains use unrounded scores.

The test gain is exploratory. The split contained 74 replies and had already been used to evaluate earlier versions. Some 2026 profile snapshots may postdate outreach.
