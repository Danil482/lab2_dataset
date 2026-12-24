"""Frozen BGE-small, CPU inference only. Inputs stay on device."""

from pathlib import Path
import hashlib
from urllib.request import urlopen
import pandas as pd
import numpy as np
from tokenizers import Tokenizer
import onnxruntime as rt

root = Path("results/v3")
root.mkdir(parents=True, exist_ok=True)
base = "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/ea104dacec62c0de699686887e3f920caeb4f3e3/"
for f, digest in [
    ("tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
    (
        "onnx/model_quantized.onnx",
        "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
    ),
]:
    path = root / Path(f).name
    if not path.exists():
        with urlopen(base + f, timeout=120) as resp:
            path.write_bytes(resp.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f)
rt.disable_telemetry_events()
opts = rt.SessionOptions()
opts.intra_op_num_threads = 5
engine = rt.InferenceSession(
    str(root / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
)
tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
tokenizer.enable_padding()
tokenizer.enable_truncation(max_length=96)


def encode(s):
    keys = sorted(set(s) - {""}, key=lambda x: (len(x), x))
    lookup = {"": np.zeros(384, dtype=np.float32)}
    for start in range(0, len(keys), 32):
        group = keys[start : start + 32]
        batch = tokenizer.encode_batch(group)
        ids = np.asarray([r.ids for r in batch], dtype=np.int64)
        mask = np.asarray([r.attention_mask for r in batch], dtype=np.int64)
        v = engine.run(
            None, dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
        )[0][:, 0, :]
        lookup.update(zip(group, v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)))
        if start % 2000 == 0:
            print(start, len(keys), flush=True)
    return np.stack([lookup[t] for t in s])


rows = []
for name in ["", "blind/"]:
    p = Path("results/v2") / name
    x = pd.read_csv(p / "texts.csv", keep_default_na=False)
    x["pair"] = pd.read_csv(p / "table.csv", usecols=["pair"]).pair
    rows.append(x)
t = pd.concat(rows).drop_duplicates("pair")
role = (t.lead_title + " " + t.lead_industry + " " + t.jobs + " " + t.headline).str.strip()
about = (t.summary + " " + t.bio).str.strip()
vectors = dict(
    role=encode(role),
    about=encode(about),
    msg=encode(t.msg.str.strip()),
    post=encode(t.post.str.strip()),
)
np.savez(root / "bge.npz", pair=t.pair.tolist(), **vectors)
