"""Semantic response profiles and campaign-specific retrieval."""

from submission.ranking import b, root as folder, np, pd
from submission.graph import e
from sklearn.preprocessing import normalize

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse
from threadpoolctl import threadpool_limits

t = pd.read_csv(folder / "texts.csv", keep_default_na=False)
docs = (
    t.lead_title
    + " "
    + t.lead_industry
    + " "
    + t.jobs
    + " "
    + t.headline
    + " "
    + t.summary
    + " "
    + t.post
)


def match(a, h, old):
    assert set(a.person).isdisjoint(h.person)
    o = pd.DataFrame(index=h.index)
    tf = TfidfVectorizer(min_df=8, ngram_range=(1, 2), max_features=18000, sublinear_tf=True)
    tf.fit(docs.loc[a.index])
    x = tf.transform(docs)

    def center(v):
        c = v[a.index].mean(axis=0)
        return normalize(v - c)

    roles = center(e["role"])
    bios = center(e["about"])
    offers = center(e["msg"])
    # Centering mitigates the shared background direction in BGE.
    dense = np.hstack([roles, bios, center(e["post"]), roles * offers * 12, bios * offers * 12])
    X = sparse.hstack([x, sparse.csr_matrix(dense * 0.5)], format="csr", dtype="f")
    # Similarity to repliers relative to other recipients of the same campaign.
    for camp, g in h.groupby("campaign"):
        k = a[a.campaign.eq(camp)]
        pos = k.index[k.label.eq(1)]
        neg = k.index[k.label.eq(0)]
        if len(pos) == 0 or len(neg) == 0:
            o.loc[g.index, "neighbor"] = 0.0
            continue
        v = X[g.index]
        s = (v @ X[pos].T).toarray()
        bg = np.asarray(v @ np.asarray(X[neg].mean(axis=0)).ravel())
        o.loc[g.index, "neighbor"] = s.mean(axis=1) - bg
    r = o.groupby(h.campaign).rank(pct=True)
    return 0.9 * old + 0.1 * r.neighbor
