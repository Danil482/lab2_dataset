# Kairos Outreach

[Lab 2 report](Lab2_report.docx)

I used the course split and compared recipients within each campaign. The combined model scored higher on validation, but the baseline ranked more pairs correctly on test.

| Model | Validation AUC | Test AUC |
| --- | ---: | ---: |
| Course baseline | 0.7394 | 0.7441 |
| Combined model | 0.7528 | 0.7050 |

## Running the experiment

Run these commands from the repository root in a fresh Python 3.10 virtual environment. Place the extracted core dataset in the data folder so it contains pairs.csv. The experiment does not use videos.

```sh
python -m pip install -r submission/requirements.txt
python semantic.py --fetch results/encoder
python run_lab.py --data data --encoder results/encoder
```

The fetch command downloads the public MiniLM model. Text processing and training run locally. The experiment writes the fold scores, model choice, predictions and evaluation results to results/experiment/.
