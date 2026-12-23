"""Campaign-level evaluation and train-only model selection for Kairos Outreach."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from baseline import SETTINGS
from kairos_outreach.metric import within_campaign_auc_ci


def save_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def measure(rows, score):
    auc, lo, hi, n = within_campaign_auc_ci(rows.label, score, rows.campaign)
    return dict(auc=auc, ci95=[lo, hi], campaigns=n)


def ordered_features(frame, pairs):
    if frame.pair.duplicated().any() or set(frame.pair) != set(pairs):
        raise ValueError('Feature keys do not match release pairs')
    return frame.set_index('pair').loc[pairs].reset_index(drop=True)


class Inputs:
    def __init__(self, work, data, with_text):
        self.work = work
        self.rows = pd.read_csv(data / 'pairs.csv', keep_default_na=False,
                                usecols=['pair', 'person', 'campaign', 'split', 'label',
                                         'lead_industry', 'lead_country', 'lead_title'])
        if self.rows.groupby('person').split.nunique().max() != 1:
            raise ValueError('A person belongs to multiple release splits')
        self.x = ordered_features(pd.read_parquet(work / 'features.parquet'), self.rows.pair)
        prefixes = dict(baseline='base_', lead='lead_', message='msg_', activity='activity_', relative='rel_')
        self.groups = {name: [c for c in self.x if c.startswith(prefix)]
                       for name, prefix in prefixes.items()}
        if not all(self.groups.values()):
            raise ValueError('Feature cache is missing a group')
        self.emb = {}
        if with_text:
            text = work / 'e5'
            cos = ordered_features(pd.read_parquet(text / 'cosine.parquet'), self.rows.pair)
            self.groups['cosine'] = list(cos)
            self.x = pd.concat([self.x, cos], axis=1)
            with np.load(text / 'embeddings.npz', allow_pickle=False) as z:
                order = pd.Index(z['pair'].astype(str)).get_indexer(self.rows.pair)
                if (order < 0).any():
                    raise ValueError('Missing pair in embedding file')
                for key in ['profile', 'posts', 'recent_posts', 'first_message', 'messages']:
                    self.emb[key] = z[key][order]

    def matrix(self, selected, indices):
        cols = [col for group in selected for col in self.groups.get(group, [])]
        return self.x.iloc[indices][cols].to_numpy(dtype=np.float32)


def folds(rows):
    groups = rows.person.to_numpy()
    k = min(5, len(np.unique(groups)))
    return GroupKFold(k).split(rows, groups=groups)


def crossfit(rows, idx, target, func):
    """Fit a supervised feature on disjoint people for every training row."""
    hold = func(idx, target)
    train = np.empty((len(idx), hold.shape[1]), dtype=np.float32)
    for i, j in folds(rows.iloc[idx]):
        train[j] = func(idx[i], idx[j])
    return train, hold


def target_features(rows, src, dst):
    y = rows.iloc[src].label
    prior = y.mean()
    result = []
    for col in ('lead_industry', 'lead_country', 'lead_title'):
        key = rows[col].str.strip().str.lower()
        stats = y.groupby(key.iloc[src]).agg(['sum', 'count'])
        means = (stats['sum'] + 30 * prior) / (stats['count'] + 30)
        result.append(key.iloc[dst].map(means).fillna(prior))
    return np.column_stack(result)


def supervised_text(matrix, labels, src, dst):
    """Normalized E5 features, ridge plus mean reply rate of 32 nearest rows."""
    x = matrix[src].astype(np.float32)
    q = matrix[dst].astype(np.float32)
    valid = np.any(x != 0, axis=1)
    out = np.full((len(q), 2), np.nan, dtype=np.float32)
    if not valid.any():
        return out
    x = x[valid]
    y = labels[src][valid]
    ridge = Ridge(alpha=10, solver='cholesky').fit(x, y)
    k = min(len(x), 32)
    for start in range(0, len(q), 192):
        query = q[start:start + 192]
        sim = query @ x.T
        nbr = np.argpartition(sim, len(x) - k, axis=1)[:, -k:]
        out[start:start + len(query), 0] = ridge.predict(query)
        out[start:start + len(query), 1] = y[nbr].mean(axis=1)
    out[~np.any(q != 0, axis=1)] = np.nan
    return out


def extras(data, key, src, dst):
    if key == 'lead_target':
        return crossfit(data.rows, src, dst, lambda i, j: target_features(data.rows, i, j))
    a, b = [], []
    for matrix in data.emb.values():
        if key == 'text_pca':
            x, q = matrix[src].astype(np.float32), matrix[dst].astype(np.float32)
            valid = np.any(x != 0, axis=1)
            if valid.sum() < 2:
                continue
            pca = PCA(n_components=min(32, matrix.shape[1], valid.sum()),
                      svd_solver='randomized', random_state=42).fit(x[valid])
            s, t = pca.transform(x), pca.transform(q)
            s[~valid] = np.nan
            t[~np.any(q != 0, axis=1)] = np.nan
        else:
            labels = data.rows.label.to_numpy()
            s, t = crossfit(data.rows, src, dst,
                            lambda i, j: supervised_text(matrix, labels, i, j))
        a.append(s)
        b.append(t)
    if not a:
        return np.empty((len(src), 0)), np.empty((len(dst), 0))
    return np.column_stack(a), np.column_stack(b)


def matrices(data, groups, src, dst, cache, part):
    a, b = [data.matrix(groups, src)], [data.matrix(groups, dst)]
    for key in ('lead_target', 'text_pca', 'text_scores'):
        if key not in groups:
            continue
        path = cache / f'{part}-{key}.npz'
        if not path.exists():
            s, t = extras(data, key, src, dst)
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp, train=s, hold=t)
            tmp.replace(path)
        with np.load(path) as z:
            a.append(z['train'])
            b.append(z['hold'])
    return np.column_stack(a), np.column_stack(b)


def predict(kind, x, q, train):
    y = train.label.to_numpy()
    if kind == 'hist':
        model = HistGradientBoostingClassifier(**SETTINGS).fit(x, y)
        return model.predict_proba(q)[:, 1]
    params = dict(n_estimators=220, learning_rate=0.035, num_leaves=12,
                  min_child_samples=60, reg_lambda=3, verbosity=-1, random_state=42, n_jobs=2)
    if kind == 'rank':
        order = np.argsort(train.campaign.to_numpy(), kind='stable')
        size = train.iloc[order].groupby('campaign', sort=False).size().tolist()
        model = LGBMRanker(objective='lambdarank', **params)
        model.fit(x[order], y[order], group=size)
        return model.predict(q)
    weights = None
    if kind == 'weighted':
        group = train.groupby('campaign').label
        opp = group.transform('size') - group.transform('sum')
        weights = np.where(y == 1, opp, group.transform('sum')).astype(float)
        weights /= weights.mean()
    model = LGBMClassifier(**params).fit(x, y, sample_weight=weights)
    return model.predict_proba(q)[:, 1]


def scale(scores):
    return (scores - scores.mean()) / max(scores.std(), 1e-12)


def cv(data, cache):
    train = np.flatnonzero(data.rows.split.eq('train'))
    rows = data.rows.iloc[train]
    results, scores = [], {}
    def trial(kind, groups):
        spec = dict(model=kind, groups=list(groups))
        tag = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
        path = cache / f'oof-{tag}.npy'
        if path.exists():
            score = np.load(path)
        else:
            score = np.empty(len(train))
            for fold, (i, j) in enumerate(folds(rows)):
                x, q = matrices(data, groups, train[i], train[j], cache, fold)
                score[j] = predict(kind, x, q, rows.iloc[i])
            tmp = path.with_suffix('.tmp.npy')
            np.save(tmp, score)
            tmp.replace(path)
        record = dict(**spec, cv=measure(rows, score))
        results.append(record)
        scores[id(record)] = score
        print(kind, groups, round(record['cv']['auc'], 5), flush=True)
        return record

    groups = ['baseline']
    best = trial('hist', groups)
    candidates = [g for g in data.groups if g not in ('baseline', 'cosine')] + ['lead_target']
    if data.emb:
        candidates.extend(['cosine', 'text_pca', 'text_scores'])
    for group in candidates:
        candidate = trial('hist', [*groups, group])
        if candidate['cv']['auc'] > best['cv']['auc']:
            groups = candidate['groups']
            best = candidate
    binary = trial('binary', groups)
    weighted = trial('weighted', groups)
    rank = trial('rank', groups)
    for classifier in [best, binary, weighted]:
        for w in (0.25, 0.5):
            blend = (1 - w) * scale(scores[id(classifier)]) + w * scale(scores[id(rank)])
            results.append(dict(model='blend', binary=classifier['model'], rank_weight=w,
                                groups=list(groups), cv=measure(rows, blend)))
    best = max(results, key=lambda item: item['cv']['auc'])
    return dict(metric='within_campaign_auc', folds='GroupKFold(5) by person inside train',
                ablations=results, selected=best)


def signature(work, data, with_text):
    paths = [Path(__file__), data / 'pairs.csv',
             work / 'features.parquet']
    if with_text:
        paths += [work / 'e5/cosine.parquet', work / 'e5/embeddings.npz']
    digest = hashlib.sha256()
    for path in paths:
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(2**20), b''):
                digest.update(block)
    return digest.hexdigest()


def final_scores(data, choice, cache):
    src = np.flatnonzero(data.rows.split.eq('train'))
    dst = np.flatnonzero(data.rows.split.isin(['val', 'test']))
    x, q = matrices(data, choice['groups'], src, dst, cache, 'final')
    kind = choice['model']
    rows = data.rows.iloc[src]
    parts = data.rows.iloc[dst][['pair', 'split']].copy()
    if kind == 'blend':
        cls = predict(choice['binary'], x, q, rows)
        rank = predict('rank', x, q, rows)
        w = choice['rank_weight']
        score = np.empty(len(dst))
        for part in ('val', 'test'):
            ix = parts.split.eq(part).to_numpy()
            score[ix] = (1-w) * scale(cls[ix]) + w * scale(rank[ix])
    else:
        score = predict(kind, x, q, rows)
    return parts.assign(score=score)[['pair', 'score']]


def run(stage, work, release, with_text):
    chosen = work / 'selection.json'
    lock = work / 'final_lock.json'
    if stage == 'final':
        if lock.exists():
            report = json.loads(lock.read_text())
        else:
            report = json.loads(chosen.read_text())
            save_json(lock, report)
        with_text = report['with_text']
    elif lock.exists():
        raise ValueError('Final model already locked; selection is complete')
    version = signature(work, release, with_text)
    cache = work / 'cv_cache' / version
    cache.mkdir(exist_ok=True, parents=True)
    data = Inputs(work, release, with_text)
    if stage == 'cv':
        report = cv(data, cache)
        report.update(with_text=with_text, input_digest=version)
        save_json(chosen, report)
        print(json.dumps(report['selected']))
        return
    if report['input_digest'] != version:
        raise ValueError('Inputs differ from the locked CV inputs')
    pred = work / 'model_final.csv'
    if not pred.exists():
        output = final_scores(data, report['selected'], cache)
        tmp = pred.with_suffix('.tmp')
        output.to_csv(tmp, index=False)
        tmp.replace(pred)
    result = work / 'results.json'
    if not result.exists():
        predictions = pd.read_csv(pred)
        joined = data.rows.merge(predictions, on='pair', validate='one_to_one')
        for part in ['val', 'test']:
            rows = joined[joined.split == part]
            if len(rows) != data.rows.split.eq(part).sum() or not np.isfinite(rows.score).all():
                raise ValueError(f'Incomplete scores for {part}')
            report[part] = measure(rows, rows.score)
        setup = work / 'setup_results.json'
        if setup.exists():
            report['baseline'] = json.loads(setup.read_text())['baseline']
        save_json(result, report)
    summary = json.loads(result.read_text())
    print(json.dumps({k: summary[k] for k in ['selected', 'val', 'test']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['cv', 'final'])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--with-text', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=min(4, os.cpu_count() or 1)):
        run(args.stage, args.work, args.data, args.with_text)
