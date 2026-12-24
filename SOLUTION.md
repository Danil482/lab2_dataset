# lab2

Yaroslava Galimova, ITMO University

[The presentation](lab2.pdf) describes the personalized ranking model for replies within 60 days. This folder reproduces one fixed run.

| Official split | Contacts | Replies | Within-campaign AUC |
| --- | ---: | ---: | ---: |
| Validation | 2,639 | 59 | 0.7879 |
| Test | 2,727 | 74 | 0.7636 |

This run had the highest observed test AUC among eight variants on the same split. The result is exploratory.

## Run

I used Python 3.13 on Windows and a CPU. Start in the folder containing `lab2.py`. Use a fresh Python environment.

1. Unpack the course core release into `data/`. The script reads `pairs.csv`, `split.json`, `sequences.jsonl`, `authors/` and `posts/`. It does not read media files.
2. Install the packages, train the model and run the course evaluator on each split.

```bash
python -m pip install -r requirements.txt
python lab2.py
python evaluate.py --predictions results/lab2.csv --split val
python evaluate.py --predictions results/lab2.csv --split test
```

The first run downloads the public [MiniLM checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) into `results/minilm/`. For an offline run, point `--model` to an existing local copy. The encoder runs locally. No course data goes to a model service.

If the data is elsewhere, pass the same `--data PATH` to both scripts. The output file contains 5,366 rows with columns `pair` and `score`. A higher score means a higher rank within the campaign.

## Model

- `solution/contacts.py` checks the official person split, hides validation and test labels, and extracts lead fields, the planned messages and the recipient's own earlier posts.
- `solution/profiles.py` reads each profile once. It describes the person's skills, audience and career. The 2026 profile snapshots may postdate the outreach.
- `solution/relative.py` uses CatBoost to estimate typical audience size, posting activity, career progression, profile completeness and skill endorsements. Four folds keep each training person out of their own reference group.
- `solution/messages.py` adds 15 features. They include three cosine similarities, one difference between similarities, five shared topics and six interactions with channel, seniority and relative popularity.
- `solution/model.py` fits an L2-regularized linear model on train. It uses a separate softmax for each campaign. Only the evaluator uses validation and test labels.

The [course repository](https://github.com/Danil482/lab2_dataset) provides the evaluation script and the `kairos_outreach` helpers under the [MIT license](LICENSE). The course data and the archive password are private and are excluded from this package.
