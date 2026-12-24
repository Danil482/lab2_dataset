"""One fixed pipeline for both held-out cohorts. Scores are used for ranking."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from submission.ranking import b, blind, fit, tr
from submission.match import match
from submission.graph import graph, propagate
from submission.missing import rule

out = Path("results/submission")


def centered(s, h):
    g = s.groupby(h.campaign)
    return ((g.rank() - 0.5) / g.transform("count") - 0.5).fillna(0)


def media(h, score):
    messages = np.load("results/v4/messages.npz")
    images = np.load("results/v4/images.npz")
    mi = pd.Index(messages["pair"]).get_indexer(h.pair)
    assert mi.min() >= 0
    q = messages["vec"][mi]
    valid = np.linalg.norm(q, axis=1) > 0
    ix = pd.Index(images["person"]).get_indexer(h.person)
    similarity = pd.Series(np.einsum("ij,ij->i", images["vec"][ix], q), index=h.index)
    similarity.loc[(ix < 0) | ~valid] = np.nan
    alignment = similarity.groupby(h.campaign).rank(pct=True).fillna(0.5)
    score, _, _ = rule(tr, h, score + 0.1 * (alignment - 0.5))
    docs = np.load(out / "original.npz")
    pages = np.load(out / "rendered.npz")
    assert np.array_equal(docs["person"], pages["person"])
    own = docs["own"] == 1
    vec = pages["vec"][own]
    lookup = pd.Series(np.arange(len(vec))).groupby(docs["person"][own]).agg(list).to_dict()
    sims = pd.Series(np.nan, index=h.index)
    for i, person in enumerate(h.person):
        if valid[i] and person in lookup:
            x = vec[lookup[person]]
            x = x[np.linalg.norm(x, axis=1) > 0]
            if len(x):
                sims.iloc[i] = (x @ q[i]).mean()
    return score + 0.10 * centered(sims, h)


def run():
    key = "test" if blind else "val"
    h = b[b.split.eq(key)].drop(columns="label")
    assert set(tr.person).isdisjoint(h.person)
    base = fit(tr, h).wide_mix
    retrieved = match(tr, h, base)
    v5 = media(h, retrieved)
    walk = propagate(graph(), tr, h).walk
    correction = 0.08 * centered(walk, h)
    groups = [h.campaign, h.has_profile]
    score = v5 + correction - correction.groupby(groups).transform("mean")
    assert h.pair.is_unique and np.isfinite(score).all()
    np.testing.assert_allclose(score.groupby(groups).mean(), v5.groupby(groups).mean(), atol=1e-12)
    pd.DataFrame(dict(pair=h.pair, score=score)).to_csv(out / f"{key}.csv", index=False)
    print(key, len(score))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
