"""Encode released texts locally with a frozen, pinned MiniLM model."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import joblib
import numpy as np

from lab2.data import DEFAULT_DATA, OUT, TEXT, load_frame

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def text_digest(frame):
    h = hashlib.sha256()
    for col in TEXT:
        h.update(col.encode()); h.update("\0".join(frame[col]).encode())
    return h.hexdigest()


def load_embeddings(cache):
    meta = json.loads((OUT / "cache" / "embeddings.json").read_text())
    if not meta["complete"] or meta["text_digest"] != text_digest(cache["frame"]):
        raise RuntimeError("Embedding cache is incomplete or stale")
    if meta["revision"] != REVISION or meta["max_tokens"] != 256:
        raise RuntimeError("Unexpected encoder configuration")
    return joblib.load(OUT / "cache" / "embeddings.joblib", mmap_mode="r")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--model-dir", required=True, help="local pinned MiniLM snapshot")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    args = p.parse_args()
    if (OUT / "selection.json").exists(): raise SystemExit("Selection is already frozen")
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    cache = load_frame(args.data); frame = cache["frame"]
    directory = Path(args.model_dir).resolve()
    if directory.name != REVISION: raise SystemExit(f"Expected snapshot {REVISION}")
    model = SentenceTransformer(str(directory), device=args.device, local_files_only=True)
    model.max_seq_length = 256
    unique = list(dict.fromkeys(t for col in TEXT for t in frame[col] if t))
    vectors = np.zeros((len(unique)+1,384), dtype=np.float32)
    index = {t:i+1 for i,t in enumerate(unique)}
    started = time.monotonic()
    for lo in range(0,len(unique),1024):
        hi = min(lo+1024,len(unique))
        vectors[lo+1:hi+1] = model.encode(unique[lo:hi], batch_size=32,
            normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        print(f"Encoded {hi}/{len(unique)} unique texts ({time.monotonic()-started:.0f}s)",flush=True)
    result = {col:vectors[[index.get(t,0) for t in frame[col]]] for col in TEXT}
    joblib.dump(result, OUT / "cache" / "embeddings.joblib")
    meta = dict(complete=True, model="sentence-transformers/all-MiniLM-L6-v2", revision=REVISION,
        max_tokens=256, dimension=384, normalised=True, unique_texts=len(unique),
        text_digest=text_digest(frame), seconds=time.monotonic()-started, device=args.device)
    (OUT / "cache" / "embeddings.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__": main()
