<div align="center">

# Kairos Outreach

**Inside one outreach campaign, who replies?**

27,495 (person, campaign) pairs · 647 replies · 85 campaigns · 8,914 people · 6,254 LinkedIn profiles with 94,366 posts

[Get the data](#get-the-data) ·
[Baseline](#baseline) ·
[Evaluate](#evaluate-your-model) ·
[Rules of use](#rules-of-use)

![code: MIT](https://img.shields.io/badge/code-MIT-2b6cb0)
![python 3.10+](https://img.shields.io/badge/python-3.10%2B-2b6cb0)
![data: on request](https://img.shields.io/badge/data-on%20request-555555)

</div>

This repository is the code half of the Kairos Outreach dataset: it reads the release,
checks it, trains a baseline and scores predictions. The data is not here. Request it and
unpack it into `data/`.

## Lab 2 submission

**Redkin Danil**: [report](submission/Lab2_Report.pdf), [comparison](submission/comparison.csv),
[test predictions](submission/predictions_test.csv), [reproduction](lab2/README.md).
Test AUC: **0.7410** versus baseline **0.7304**; the paired improvement interval includes zero.

## The task

An example first. A campaign sends the same sequence of messages to 400 people, and twelve
of them reply. Your model gives each of the 400 a score. Take one person who replied and one
who did not. If the replier has the higher score, that two counts as right. The metric is
the share of such twos your model gets right, over every campaign: **the AUC inside a
campaign**.

The question is not which campaign gets replies, but who replies inside one campaign.
Anything that is the same for a whole campaign (its text, its timing, its sender) cannot
raise this number, and the metric is built that way on purpose.

- **Pair:** a person who was sent at least one message of a campaign.
- **Label:** 1 when the person sent a real reply within 60 days of the campaign's first
  message to them, else 0. Automatic replies (out of office, bounces) do not count. Only
  pairs whose 60 days were observed, and only campaigns with at least one reply, are in.
- **Metric:** the AUC inside a campaign, pooled over campaigns. A campaign counts only where
  its part holds a reply and a non-reply. The 95 % interval resamples campaigns.

**Split.** 8 : 1 : 1 by person, seed 42, fixed in `split.json`. All pairs of one person sit
in one part, because one person was contacted by several campaigns and a model must not meet
the same person in train and in test. Train on train, choose on val, report on test.

| part | people | pairs | replies | campaigns that count |
|---|---:|---:|---:|---:|
| train | 7,131 | 22,129 | 514 | 83 |
| val | 892 | 2,639 | 59 | 34 |
| test | 891 | 2,727 | 74 | 38 |

The test part holds 74 replies, so its interval is wide, about ±0.07. A step you claim
should clear it.

## Get the data

1. **Request the password** with the form on the download page
   [kairos-labs.ai/outreach](https://kairos-labs.ai/outreach/). It comes by e-mail. The
   volumes are on the same page, each with a direct Google Drive link. A volume is too large
   for Drive to scan for viruses, so its link opens a warning page first: press **Download
   anyway**. If Drive says the download quota is exceeded, try again the next day.
2. **Download the core archive**, the three volumes `lab2_core.7z.001` to `.003` (31.0 GB):
   the tables, the message sequences, the campaign plans, the profiles, the posts, the
   media manifest, the images and the PDFs. The baseline needs nothing else. The video
   archive (three volumes, 22.7 GB) adds the post videos at 360p.
3. **Check** every volume against its SHA-256:
   ```
   certutil -hashfile lab2_core.7z.001 SHA256    # Windows
   sha256sum lab2_core.7z.*                      # Linux / macOS
   ```
   ```
   dfcbd7ded48ba8508e2f5d86d9bf4fefc2c45d5725e925dad0abbf8600be0e5c  lab2_core.7z.001
   ef4c54de78f545f09288ba7060e4216964a89db3bf81876a33354cf980af1e23  lab2_core.7z.002
   34639aea6188a9e803d3964671d7936097a6a91cda980a3decd83507b16e9fc5  lab2_core.7z.003
   329615f89ce2a67f36b7e10e9a2b2cb4db0241d0a68a7cfb22e9f6921a3631ac  lab2_video.7z.001
   e86294b90694cbfe2bf96f5ed7126dcd6ed355c20b91546c0bc5450df12828f3  lab2_video.7z.002
   46c673d2788f3ec4eee7bf3de3b84e5269a4454d1dc5cf40db649b6bca10c9d9  lab2_video.7z.003
   ```
4. **Unpack into `data/`** of this repository. 7-Zip asks for the password and picks up the
   other volumes itself:
   ```
   7z x lab2_core.7z.001 -odata
   ```
   The video archive unpacks into the same `data/media/`.
5. **Check the release**: `python -m kairos_outreach.check` must print `release ok`.

```
data/
├── pairs.csv              pair, person, campaign, split, label, first_step, first_channel,
│                          lead_title, lead_industry, lead_country, lead_email
├── sequences.jsonl        each pair's planned sequence: pair, steps (step, channel,
│                          branch, delay_days, subject, text)
├── campaigns/CAMPAIGN_n.json   each campaign's steps as templates
├── people.csv             person, has_profile, in_kairos
├── authors/AUTHOR_n.json  the LinkedIn profile of a person with one
├── posts/AUTHOR_n.json    the person's posts published before the first message
├── media/<ab>/<sha256>.<ext>   every media file, once, named by its content hash
├── media/manifest.jsonl   which post carries which file
├── split.json             the people of each part
└── README.md              the release's own notes
```

Keep the data somewhere else? Every script takes `--data <folder>`.

## Quickstart

```
git clone https://github.com/Danil482/lab2_dataset.git
cd lab2_dataset
pip install -r requirements.txt

python -m kairos_outreach.check   # the release is complete and the split is the fixed one
python baseline.py                # train and score the baseline, a minute on a laptop
python evaluate.py --predictions results/predictions/baseline.csv
```

## Baseline

Gradient boosting (scikit-learn's `HistGradientBoostingClassifier`, settings fixed in
`baseline.py`, seed 42) over columns that read no text and no media: the first contact's
channel and step, the lead's list fields (is a title, an industry, a country filled, the
title's length and seniority, the kind of e-mail), the profile's counts (followers,
positions, schools, skills, languages, premium, the lengths of headline and summary) and the
posts before the first message (how many, their reactions, comments and reposts, how often,
which formats). Trained on train, nothing tuned, scored on val and test.

| | AUC inside a campaign, val | test |
|---|---:|---:|
| **baseline** | **0.7381** [0.643, 0.836] | **0.7304** [0.635, 0.785] |
| random scores | 0.50 | 0.50 |

Most of the baseline's lead comes from the person's follower count. The words and the media
are yours: the profile's text, the posts, the pictures and the messages of the sequence.

## Evaluate your model

Write one row per pair with its `pair` and a `score` (higher means more likely to reply):

```
pair,score
PAIR_1,0.031
```

```
python evaluate.py --predictions my_predictions.csv            # test
python evaluate.py --predictions my_predictions.csv --split val
```

It prints the AUC inside a campaign with its interval, and refuses a file that misses a
pair of the part. Only the order of scores inside each campaign matters.

## Working with the data

```python
from kairos_outreach.data import load_pairs, load_sequences, load_campaigns, load_posts

pairs = load_pairs()            # one row per pair, with split and label
steps = load_sequences()        # every step of each pair's planned sequence
plans = load_campaigns()        # each campaign's steps as templates
posts = load_posts()            # posts before the first message, per author
```

Things that are easy to get wrong:

- **The planned sequence, not the sent one.** A pair's sequence gives every step of its
  campaign, written for that person, whether the step was sent or not. Which steps a person
  really got is not given: a reply stops the sequence, so that list would give the label
  away. `branch` marks a step sent only on a condition (a message after an accepted invite).
- **No times.** Send times and a person's position in a campaign's list are not given. In
  this data they tell how a campaign was run, not who replies.
- **Posts before the first message.** A person's posts end before the first message of any
  campaign to them. A person who is also a Kairos Dataset author (`in_kairos`) has more posts
  there, under the same `AUTHOR_n` code. Use only the posts before the first message, or
  your model reads the future.
- **Profiles were read in 2026**, after most messages: they describe the person as of the
  crawl, and `followers` is the audience at the crawl.
- **Not everyone has a profile.** 77 % of pairs do. A missing profile is missing, not empty.
- **Tags.** People, organisations, links, e-mails, phones and handles are replaced by tags.
  In the messages, `⟨RECIPIENT⟩` is the person the message went to, `⟨RECIPIENT_ORG⟩` their
  company, and `⟨SENDER⟩` any sender person, company or product, or a whole template sentence
  that could point at the sender. `⟨QUOTE⟩` is a phrase the recipient wrote or a quoted
  phrase. The release README lists every tag.

## Rules of use

The text is pseudonymised. The pictures, videos and PDFs are not.

- **Do not re-identify anyone**, people or senders. Do not try to link a code to a real
  person or company, do not search the web for a phrase of the data to find its author, and
  do not publish examples that would let others do it.
- **Keep the data inside your course, project or research.** Do not re-host it or pass on
  the password.

The MIT license of this repository covers the code, not the data.

## Source

B2B outreach campaigns by e-mail and LinkedIn, 2024 to 2026, and the public LinkedIn profiles
and posts of the people they reached, collected and sponsored by [SOMIN](https://somin.ai) in
2026 for the [ITMO University](https://itmo.ru) course *Social Media Analytics, Agents & LLMs*.
The senders of the messages are not named in the data.

## Citation

```bibtex
@misc{kairos2026outreach,
  author       = {{Kairos}},
  title        = {Kairos Outreach: who replies inside one outreach campaign},
  year         = {2026},
  howpublished = {\url{https://kairos-labs.ai/}},
  note         = {Data sponsored by SOMIN}
}
```

## License

Code: [MIT](LICENSE). Data: the rules of use above.
