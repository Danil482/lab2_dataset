"""Label-free text and audience features for the fixed outreach release."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Memory
from sklearn.feature_extraction.text import TfidfVectorizer

from kairos_outreach import features
from kairos_outreach.data import load_pairs, load_profile, load_sequences


def encode(texts, model_name, cache):
    unique, inverse = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
    key = hashlib.sha256((REVISION + model_name + '\0' + '\0'.join(unique)).encode()).hexdigest()
    path = Path(cache) / (key + '.npy')
    if not path.exists():
        import torch
        from transformers import AutoModel, AutoTokenizer

        path.parent.mkdir(parents=True, exist_ok=True)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=REVISION)
        model = AutoModel.from_pretrained(model_name, revision=REVISION).eval().to(device)
        if device == 'cuda':
            model.half()
        vectors = np.empty((len(unique), model.config.hidden_size), dtype=np.float32)
        order = np.argsort([len(t) for t in unique])
        with torch.inference_mode():
            for i in range(0, len(order), 64):
                idx = order[i:i+64]
                batch = tokenizer(unique[idx].tolist(), padding=True, truncation=True,
                                  max_length=256, return_tensors='pt').to(device)
                hidden = model(**batch).last_hidden_state.float()
                mask = batch.attention_mask.unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1)
                vectors[idx] = torch.nn.functional.normalize(pooled).cpu().numpy()
        np.save(path, vectors)
    return np.load(path)[inverse.ravel()]


def text_features(pairs, data, model, cache):
    profiles = {}
    for person in pairs.person.unique():
        if (Path(data) / 'authors' / f'{person}.json').exists():
            p = load_profile(person, data)
            profiles[person] = ' '.join(str(p.get(k) or '') for k in ('headline', 'summary'))
    profile = (pairs.lead_title + ' ' + pairs.lead_industry + ' ' +
               pairs.person.map(profiles).fillna('')).str.strip()
    steps = load_sequences(data)
    steps['message'] = steps.subject.fillna('') + ' ' + steps.text.fillna('')
    messages = pairs.pair.map(steps.groupby('pair').message.agg(' '.join)).fillna('')
    out = pd.DataFrame(index=pairs.index)
    out['message_length'] = messages.str.len()
    out['steps'] = pairs.pair.map(steps.groupby('pair').size())
    train = pairs.split.eq('train')
    a, b = lexical(profile, messages, train)
    out['tfidf'] = np.asarray(a.multiply(b).sum(axis=1)).ravel()
    u, v = np.split(encode(('query: ' + messages).tolist() +
                           ('passage: ' + profile).tolist(), model, cache), 2)
    out['e5'] = (u * v).sum(1)
    for name in ('tfidf', 'e5', 'message_length'):
        out[name+'_rank'] = out.groupby(pairs.campaign)[name].rank(pct=True)
    return out


def audience(pairs):
    # Unlabelled campaign rosters are available for the entire fixed batch.
    roster = pd.crosstab(pairs.person, pairs.campaign).clip(upper=1).astype(float)
    m = roster.to_numpy()
    size = m.sum(0)
    common = m.T @ m
    jac = common / (size[:, None] + size - common)
    np.fill_diagonal(jac, 0)
    c = roster.columns.get_indexer(pairs.campaign)
    other = m[roster.index.get_indexer(pairs.person)]
    other[np.arange(len(c)), c] = 0
    overlap = other * jac[c]
    out = pd.DataFrame(index=pairs.index)
    out['other_count'] = other.sum(1)
    out['jaccard_max'] = overlap.max(1)
    out['jaccard_sum'] = overlap.sum(1)
    out['unusual_memberships'] = (other * (common[c] < 5)).sum(1)
    out['audience_size'] = size[c]
    out['count_rank'] = out.groupby(pairs.campaign).other_count.rank(pct=True)
    for field in ('lead_country', 'lead_industry', 'lead_title'):
        out[field+'_frequency'] = pairs.groupby(['campaign', field]).pair.transform('size') / size[c]
    return out, other



REVISION = '614241f622f53c4eeff9890bdc4f31cfecc418b3'
CACHE = Path(__file__).resolve().parent / 'results' / 'cache'
memory = Memory(CACHE, verbose=0)


@memory.cache
def lexical(profile, messages, train):
    tfidf = TfidfVectorizer(min_df=3, sublinear_tf=True, max_features=50000)
    tfidf.fit(pd.concat([profile[train], messages[train]]))
    return tfidf.transform(profile), tfidf.transform(messages)


@memory.cache
def numeric(data, fingerprint):
    return features.build(data).drop(columns=['pair', 'person', 'campaign', 'split', 'label'])


def inputs(data, model):
    data = Path(data).resolve()
    pairs = load_pairs(data)
    files = [data / name for name in ('pairs.csv', 'people.csv')]
    files += sorted(data.glob('authors/*.json'))
    files += sorted(data.glob('posts/*.json'))
    files += [Path(features.__file__), Path(__file__)]
    key = hashlib.sha256()
    for path in files:
        stat = path.stat()
        key.update(f'{path}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
    base = numeric(data, key.hexdigest())
    seq = (data / 'sequences.jsonl').stat()
    key.update(f'{seq.st_size}:{seq.st_mtime_ns}:{REVISION}'.encode())
    clean = pairs.drop(columns='label')
    texts = memory.cache(cached_text)(clean, data, model, key.hexdigest())
    overlap, other = memory.cache(audience)(clean)
    return pairs, pd.concat([base, texts, overlap], axis=1), other


def cached_text(pairs, data, model, fingerprint):
    return text_features(pairs, data, model, CACHE)
