# SMA Lab 2 · Who replies within 60 days?

I tested whether the wording of a planned outreach message helps rank recipients within the same campaign. I used the fixed split by person with 22,129 training pairs, 2,639 validation pairs and 2,727 test pairs. The course metric compares each person who replied with each non-responder in the same campaign and pools these comparisons across campaigns.

## Model selection

I kept the baseline gradient boosting settings and seed 42 fixed, changing only the features.

- **A · Baseline.** I used the supplied contact, profile and post statistics. Validation AUC was 0.7377.
- **B · Text similarity.** I added TF-IDF cosine similarities between the planned message and three sources: job title, profile and earlier posts. I fitted TF-IDF on training documents only and flagged missing text. Validation AUC fell to 0.7351.
- **C · Message features.** I added message length, the signed length difference from the campaign template and the number of quote tags. Validation AUC rose to 0.7411. I selected C before evaluating it on test.

On test, **C reached 0.7697** against 0.7304 for A. I resampled the same 38 eligible campaigns for both models 10,000 times. The paired AUC difference was +0.0393 with a 95% interval of [0.0098, 0.0653]. The test split contained only 74 replies.

## Three follow-up checks on validation

1. Removing TF-IDF and its missingness indicators from C gave **0.7579**. The simpler variant looks promising, though the paired interval for its change from C includes zero.
2. Removing just the length difference from C gave **0.7232**. The difference varied within only five training campaigns, so its contribution may depend heavily on the campaign.
3. For 611 pairs, the channel at the recorded first step differed from the recorded first channel. I masked message features for these pairs and refitted TF-IDF. Validation AUC was **0.7520**.

I found little evidence that lexical similarity itself improves ranking. The planned step is a proxy for first contact, and some profiles were collected after outreach. These results cannot establish that personalizing a message causes more replies.

I ran the follow-up checks after seeing the original test scores. A separate exploratory ranking ensemble scored 0.7587 on the same test split. I kept the original model selection fixed.

## Reproduction

I used Python 3.12. Install the packages in `requirements-lab2.txt`, unpack the core release into `data/` and run `Lab2.ipynb` from the repository root. The notebook runs the official release check and test evaluator. It writes predictions and summary metrics under `results/short/`.
