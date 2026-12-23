import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from signals import clean, histories, plans
from kairos_outreach.data import load_pairs

URL = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
FILES = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "onnx/model_quint8_avx2.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
}


def weights(directory, download=False):
    paths = []
    for remote, digest in FILES.items():
        dest = Path(directory) / Path(remote).name
        if download and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(URL + remote, timeout=120) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Downloaded file checksum mismatch")
            dest.write_bytes(data)
        if not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected verified MiniLM file at {dest}")
        paths.append(str(dest))
    return paths


def vectorize(fields, directory):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok, model = weights(directory)
    tokenizer = Tokenizer.from_file(tok)
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=128)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    corpus = sorted({x[:1800] for field in fields.values() for x in field if x})
    index = {x: i + 1 for i, x in enumerate(corpus)}
    matrix = np.zeros((len(corpus) + 1, 384), dtype=np.float32)
    # With dynamic quantization, batching can change a text's embedding.
    for i, text in enumerate(corpus, 1):
        ids = np.array([tokenizer.encode(text).ids], dtype=np.int64)
        hidden = session.run(
            None,
            dict(
                input_ids=ids, attention_mask=np.ones_like(ids), token_type_ids=np.zeros_like(ids)
            ),
        )[0]
        mean = hidden[0].mean(axis=0)
        matrix[i] = mean / max(np.linalg.norm(mean), 1e-9)
        if i % 4000 == 0:
            print(f"Encoded {i}/{len(corpus)} distinct documents", flush=True)
    return {k: matrix[[index.get(x[:1800], 0) for x in v]] for k, v in fields.items()}


def enrich(base, root, directory):
    keys = base[["pair", "person"]]
    leads = load_pairs(root).set_index("pair").loc[keys.pair].reset_index()
    hist = histories(Path(root), base.loc[base.has_profile.eq(1), "person"].unique())
    msg = plans(Path(root))
    if set(msg.index) != set(keys.pair):
        raise ValueError("Plan coverage mismatch")
    frame = keys.join(hist, on="person").join(msg, on="pair")
    docs = {k: frame.pop(k).fillna("") for k in ("bio", "posts", "expertise", "plan")}
    docs["role"] = (leads.lead_title + " " + leads.lead_industry).map(clean)
    frame = frame.drop(columns=["pair", "person"])
    vec = vectorize(docs, directory)
    for a, b in [
        ("plan", "bio"),
        ("plan", "posts"),
        ("plan", "expertise"),
        ("plan", "role"),
        ("role", "bio"),
        ("role", "expertise"),
        ("bio", "posts"),
    ]:
        dot = np.einsum("ij,ij->i", vec[a], vec[b])
        frame["semantic_" + a + "_" + b] = np.where((docs[a] != "") & (docs[b] != ""), dot, np.nan)
    return frame


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--fetch", required=True, type=Path)
    weights(p.parse_args().fetch, download=True)
