"""Campaign-local semantic graph and reply-seeded personalized PageRank."""

from submission.ranking import b, np, pd

z = np.load("results/v3/bge.npz")
idx = pd.Index(z["pair"]).get_indexer(b.pair)
assert idx.min() >= 0 and b.pair.is_unique
e = {key: z[key][idx] for key in ["role", "about", "msg", "post"]}
from scipy import sparse
from threadpoolctl import threadpool_limits


def graph():
    # Candidate edges point only to training people, never to validation/test.
    x = np.hstack([e["role"], 0.8 * e["about"], 0.6 * e["post"]])
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    rows = []
    cols = []
    vals = []
    for _, g in b.groupby("campaign"):
        dest = g.index[g.split.eq("train")].to_numpy()
        if not len(dest):
            continue
        for start in range(0, len(g), 256):
            src = g.index[start : start + 256].to_numpy()
            s = x[src] @ x[dest].T
            s[src[:, None] == dest[None, :]] = 0
            k = min(32, len(dest))
            top = np.argpartition(-s, k - 1, axis=1)[:, :k]
            i, j = np.where(np.take_along_axis(s, top, axis=1) > 0)
            rows.append(src[i])
            cols.append(dest[top[i, j]])
            vals.append(np.exp(12 * (s[i, top[i, j]] - 1)))
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(b), len(b)),
        dtype=float,
    )


def normalize(m):
    return sparse.diags(1 / np.maximum(m.sum(axis=1).A1, 1e-12)) @ m


def propagate(G, a, h):
    assert set(a.person).isdisjoint(h.person)
    W = G[a.index][:, a.index]
    # Symmetrize, then add a self-loop only to isolated training nodes.
    W = W.maximum(W.T)
    P = normalize(W + sparse.diags((W.sum(axis=1).A1 == 0).astype(float)))
    Q = normalize(G[h.index][:, a.index])
    y = a.label.to_numpy()
    seed = np.column_stack([y, 1 - y])
    z = seed.copy()
    for _ in range(30):
        z = 0.15 * seed + 0.85 * (P.T @ z)
    assert np.allclose(z.sum(0), seed.sum(0))

    def ratio(src):
        v = Q @ src
        return (v[:, 0] + 0.02) / (v.sum(1) + 0.5)

    out = pd.DataFrame(
        dict(walk=ratio(z), near=ratio(seed), centrality=Q @ z.sum(1)), index=h.index
    )
    out.loc[Q.getnnz(axis=1) == 0, :] = np.nan
    return out
