"""Compare stronger regularization and within-campaign preference learning on train."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

# A Drive copy of this script can run from the checkout working directory.
sys.path.insert(0, str(Path.cwd()))
from baseline import SETTINGS
from kairos_outreach.metric import within_campaign_auc_ci


def measure(rows, pred):
    auc, lo, hi, n = within_campaign_auc_ci(rows.label, pred, rows.campaign)
    return dict(auc=auc, ci95=[lo, hi], campaigns=n)


def pair_rank(x, rows):
    rng = np.random.default_rng(42)
    differences = []
    for _, group in rows.reset_index(drop=True).groupby('campaign'):
        pos = group.index[group.label == 1].to_numpy()
        neg = group.index[group.label == 0].to_numpy()
        if len(pos) and len(neg):
            # A common sampling fraction preserves the metric's campaign weights.
            count = max(1, int(0.25 * len(pos) * len(neg)))
            differences.append(x[rng.choice(pos, count)] - x[rng.choice(neg, count)])
    diff = np.vstack(differences)
    y = rng.integers(0, 2, len(diff))
    diff[y == 0] *= -1
    model = LogisticRegression(C=0.012, fit_intercept=False, max_iter=300)
    return model.fit(diff, y)


def run(data, work):
    pairs = pd.read_csv(data / 'pairs.csv', usecols=['pair', 'person', 'campaign', 'split', 'label'])
    # Test targets are discarded before any fit or evaluation.
    pairs.loc[pairs.split == 'test', 'label'] = np.nan
    x = pd.read_parquet(work / 'features.parquet').set_index('pair').loc[pairs.pair]
    x = x.filter(regex='^(base_|lead_|activity_|rel_)').reset_index(drop=True)
    rows = pairs.loc[pairs.split == 'train'].reset_index(drop=True)
    ids = pairs.index[pairs.split == 'train'].to_numpy()
    val = pairs.index[pairs.split == 'val'].to_numpy()
    def fit_predict(src, dst):
        xtrain, xtarget = x.iloc[src], x.iloc[dst]
        cfg = dict(SETTINGS, max_leaf_nodes=6, max_iter=220, min_samples_leaf=100,
                   l2_regularization=3, early_stopping=False)
        smooth = HistGradientBoostingClassifier(**cfg).fit(xtrain, pairs.label.iloc[src])
        # Empirical CDFs learned only on fold-training people. Missingness is explicit.
        def transform(frame):
            cols = []
            for name in xtrain:
                observed = np.sort(xtrain[name].dropna().values)
                v = frame[name].to_numpy()
                rank = np.searchsorted(observed, v) / max(1, len(observed))
                rank[np.isnan(v)] = 0.5
                cols.extend([rank, np.maximum(0, rank - 0.5), np.isnan(v)])
            return np.column_stack(cols).astype('float32')
        ranker = pair_rank(transform(xtrain), pairs.iloc[src])
        t = ranker.decision_function(transform(xtarget))
        h = smooth.decision_function(xtarget)
        return {'shallow_hist': h, 'pairwise_linear': t, 'equal_logit_blend': (h+t)/2}
    oof = {}
    for i, j in GroupKFold(5).split(rows, groups=rows.person):
        for name, score in fit_predict(ids[i], ids[j]).items():
            oof.setdefault(name, np.empty(len(ids)))[j] = score
    cv = {name: measure(rows, score) for name, score in oof.items()}
    winner = max(cv, key=lambda n: cv[n]['auc'])
    incumbent = json.loads((work/'results.json').read_text())['selected']['cv']['auc']
    report = dict(reference_cv=incumbent, cv=cv, candidate=winner)
    if cv[winner]['auc'] > incumbent:
        hold = pairs.index[pairs.split.isin(['val', 'test'])].to_numpy()
        score = fit_predict(ids, hold)[winner]
        pred = pairs.iloc[hold][['pair']].assign(score=score)
        temp_pred = work / 'model_refined.tmp.csv'
        pred.to_csv(temp_pred, index=False)
        temp_pred.replace(work / 'model_refined.csv')
        report['val'] = measure(pairs.iloc[val], score[pairs.iloc[hold].split.eq('val')])
    target = work/'refine_cv_results.json'
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(target)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.data, args.work)
