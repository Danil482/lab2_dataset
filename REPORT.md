# Kairos Outreach · direct_independent

Most experiments were lost when the remote GPU server was deleted. This report covers the reconstructed final model.

| Split | Pairs | Replies | Within-campaign AUC | 95% campaign bootstrap CI |
|---|---:|---:|---:|---:|
| Validation | 2,639 | 59 | 0.8333 | 0.7713–0.8992 |
| Test | 2,727 | 74 | 0.8209 | 0.7577–0.8624 |

## Method

The model ranks recipients by likelihood of replying within 60 days. Features combine profile and activity statistics, multilingual E5 and TF-IDF message similarity, and audience overlap in a recipient–campaign graph. Each row excludes its own campaign from the membership vector.

The direct score combines the LightGBM logit (60%) and Conditional Choice utility (40%). Conditional Choice uses a softmax over recipients in each campaign and learns effects for individual memberships and ordered campaign pairs.

The independent correction sums smoothed membership log-odds differences between responders and nonresponders. Within each campaign and split, the final score combines the direct percentile rank (90%) and correction percentile rank (10%).

## Evaluation

Training used 22,129 pairs from 7,131 people. Five-fold person-grouped cross-validation gave 0.7695 AUC for comparisons within folds. The final fit masked validation and test labels. The graph uses the full unlabeled archive. Contact dates are hidden, so some memberships may postdate the message. Results apply to retrospective ranking.
