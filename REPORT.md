# Who replies within a campaign?

**Kozhukhar Bogdan**

[Run the solution](#how-to-run-the-solution) · [Notebook](Lab2.ipynb) · [Test predictions](predictions.csv)

On the Kairos Outreach test set, my ensemble reached a within-campaign AUC of **0.8081**. The course baseline scored **0.7304**. I fitted the models using only training labels, but I saw several test results before choosing which model to submit. That choice may have inflated the score.

## How I scored the predictions

Take two people in the same campaign. One replied within 60 days of first contact and the other didn't. The model earns one point for ranking the first person higher, half a point for a tie and zero otherwise. Automatic replies don't count.

The [course evaluator](kairos_outreach/metric.py) does this for every such pair and divides the total points by the number of comparisons. A campaign with two replies and 30 non-replies contributes 60 comparisons. A campaign with no replies contributes none.

The split keeps all records for a person together, even if several campaigns contacted them.

| Split | People | Person–campaign pairs | Replies | Eligible campaigns | Comparisons |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 7,131 | 22,129 | 514 | 83 | 217,139 |
| Validation | 892 | 2,639 | 59 | 34 | 3,020 |
| Test | 891 | 2,727 | 74 | 38 | 3,515 |

## What helped on validation

I first tried matching the wording of each planned message sequence to the recipient's contact list entry, LinkedIn profile and up to eight recent posts they wrote. I fitted TF-IDF on training text and added the three cosine similarities to the baseline trees. I also fixed the post count for feeds containing only reposts. Together, these changes moved validation AUC from 0.7377 to 0.7416.

Campaign lists gave me another way to compare recipients. If someone's job title appears on one list but is missing from another, the gap may say something about how the team compiled that second list. I measured how often campaigns shared recipients in training and used that overlap to find similar lists.

Two rankers used this overlap to adjust the text model's ranking. The first combined boosted trees with a pairwise model trained to rank people who replied above those who didn't. The second added career history and a listwise model that considered each campaign's recipients together. The adjustment was largest when both rankers put someone near the same end of the list.

| Model at each step | Validation AUC |
| --- | ---: |
| Course baseline, local run | 0.7377 |
| With message similarity and corrected post counts | 0.7416 |
| With both campaign rankers | 0.8124 |
| With adjustments for group reply rates | 0.8402 |
| Full ensemble | **0.8671** |

The jump from 0.7416 to 0.8124 was the largest. I changed the features and the training objective together, so I can't tell how much of that gain came from list overlap alone.

I then grouped people by how often they appeared on similar lists and which contact fields were filled in. For each group, I compared the actual number of training replies with the number I'd expect from the campaigns' training reply rates. Small differences left the ranking unchanged.

To learn which rankings to correct, I split the training recipients into four folds. I scored each fold with models fitted on the other three, so each prediction came from a model that hadn't seen that person. I trained the correction on comparisons within the same campaign and fold, then capped it at 0.15 in either direction.

I also used fixed rules for contact channels and activity on LinkedIn. For example, given similar reaction counts, the model favors authors whose posts drew more comments.

## How to read the result

| Model | Validation AUC (95% interval) | Test AUC (95% interval) |
| --- | ---: | ---: |
| Course baseline | 0.7377 [0.6422, 0.8356] | 0.7304 [0.6347, 0.7854] |
| Final ensemble | 0.8671 [0.8089, 0.9220] | **0.8081** [0.7270, 0.8608] |

Across 3,515 test comparisons, the ensemble earned 2,840.5 points and the baseline earned 2,567.5. That's a gain of 273 points, or 0.0777 AUC. The ensemble did better in 20 campaigns, worse in six and tied in 12.

One campaign alone accounted for 728 comparisons. To see whether a single campaign drove the result, I dropped each campaign in turn. The gain stayed between 0.0636 and 0.0883 AUC.

The evaluator resamples campaigns 1,000 times to get the intervals in the table. To estimate the uncertainty in the difference, I drew 10,000 bootstrap samples of campaigns and scored both models on the same draws. The 95% interval for the gain was [0.0449, 0.1363].

The intervals reflect variation across campaigns. They don't account for model selection. A later two-stage model illustrates the risk of relying on either split alone. It beat the ensemble on validation (0.8800) but fell behind on test (0.7597).

## What I'd need before sending a campaign

I ranked recipients using the full set of campaign lists. For each recipient, the model used entries from other campaigns without their reply labels. Some of those entries may have appeared after the first message.

The posts predate first contact, but Kairos collected the profiles in 2026, after most of the messages went out. The release also omits send times, so I used training post dates to estimate which job a recipient held around the time of contact. For an independent check, I'd need new recipients and a snapshot of their records from the day of contact.

## Data used in this run

I unpacked the tables, planned messages, campaign files, profiles, posts and media manifest. The release checker verified the records and the split, then stopped because 102,073 core media files were missing. Neither the baseline nor the ensemble reads those files.

## How to run the solution

### Set up the environment

If you're starting from scratch, clone the branch that contains the solution. Skip this step if you already have the branch open.

```sh
git clone --branch Kozhukhar-Bogdan-solution --single-branch https://github.com/EndorFlem/lab2_dataset.git
cd lab2_dataset
```

Follow the [dataset instructions](README.md#get-the-data) to unpack the core archive. Run the commands below from the repository root in Bash or Zsh. I used Python 3.13.15 and `uv`. If you keep the data elsewhere, change `KAIROS_DATA` to the directory containing `pairs.csv`.

```sh
export KAIROS_DATA="$PWD/data"
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Check the submitted predictions

To verify the test score without retraining, run the course evaluator on [predictions.csv](predictions.csv).

```sh
python evaluate.py --data "$KAIROS_DATA" --split test --predictions predictions.csv
```

Expect **0.8081** within-campaign AUC for 2,727 test pairs. The evaluator counts 38 campaigns with both replies and non-replies.

### Train the baseline and the ensemble

Run [baseline.py](baseline.py) for the course baseline. To reproduce my submission, use [consensus.py](consensus.py) with `--engagement`. Omitting the flag runs an earlier ensemble. Each invocation fits the model on `train`. The `--split` argument selects which recipients to score.

```sh
python baseline.py --data "$KAIROS_DATA"

python consensus.py --engagement --data "$KAIROS_DATA" --split val
python evaluate.py --data "$KAIROS_DATA" --split val \
  --predictions results/predictions/consensus_engagement_val.csv

python consensus.py --engagement --data "$KAIROS_DATA" --split test
python evaluate.py --data "$KAIROS_DATA" --split test \
  --predictions results/predictions/consensus_engagement_test.csv
```

The ensemble should score **0.8671** on validation and **0.8081** on test. The scripts write new files under `results/predictions/` and leave the submitted CSV untouched.

### Run the notebook

From the same shell, open [Lab2.ipynb](Lab2.ipynb) in JupyterLab.

```sh
uv pip install jupyterlab ipykernel matplotlib
python -m jupyterlab Lab2.ipynb
```

Select the Python kernel from `.venv` and choose **Run All Cells**. The notebook retrains the baseline and the validation models. For the test comparison, it reads the submitted `predictions.csv`.
