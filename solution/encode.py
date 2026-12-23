"""Build embeddings.npz from the core release and local BGE-M3 weights or a complete cache."""

import argparse
import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .profiling import encoders
from .profiling.documents import read_corpus

BATCH_SIZE = 48
WIDTH = 1024


def read_cache(path, texts, work):
    """Check a single, complete encoding run in a read-only SQLite snapshot."""
    pending = {hashlib.sha256(text.encode()).hexdigest(): text for text in texts}
    uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro"
    signature = None
    result = {}
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("BGE cache failed SQLite integrity check")
        for i, (key, blob) in enumerate(db.execute("SELECT key, vec FROM features")):
            if i % 1000 == 0:
                encoders._check_stop(work)
            if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}:[a-f0-9]{64}", key):
                raise ValueError("Malformed BGE cache key")
            prefix, uid = key.split(":")
            if signature is None:
                signature = prefix
            if prefix != signature:
                raise ValueError("Expected one BGE cache signature")
            if uid not in pending:
                raise ValueError("Unexpected or duplicate BGE text hash")
            if not isinstance(blob, bytes) or len(blob) != WIDTH * np.dtype(np.float32).itemsize:
                raise ValueError("Invalid cached BGE vector size")
            result[pending.pop(uid)] = np.frombuffer(blob, dtype=np.float32)
    if pending:
        raise ValueError(f"Missing BGE vectors for {len(pending)} corpus texts")
    return result


def run(data, work, text_model=None, device="cuda", cache_only=None):
    if (text_model is None) == (cache_only is None):
        raise ValueError("Choose exactly one local model or read-only cache")
    data, work = Path(data), Path(work)
    work.mkdir(parents=True, mode=0o700, exist_ok=True)
    encoders._check_stop(work)
    target = work / "embeddings.npz"
    if any(work.iterdir()):
        raise FileExistsError("Use a new or empty work directory")
    if text_model is not None:
        text_model = Path(text_model).resolve(strict=True)
        if not text_model.is_dir():
            raise ValueError("Expected a local BGE-M3 model directory")
        import torch

        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

    corpus = read_corpus(data)
    docs = corpus.documents
    if not docs.message.str.len().any() or not docs.template.str.len().any():
        raise ValueError("No readable message or template text")
    # PDF texts affect the length-sorted BGE batches even though they are not pooled.
    files = encoders._pdf_files(data, corpus)
    pdf_text, errors = encoders._extract_pdf_text(files, work)
    texts = encoders._texts(docs) | set(pdf_text.values())
    if cache_only is not None:
        vectors = read_cache(cache_only, texts, work)
    else:
        vectors = encoders._encode_text(text_model, texts, work, device, BATCH_SIZE)
    if vectors.keys() != texts or any(
        v.shape != (WIDTH,)
        or v.dtype != np.float32
        or not np.isfinite(v).all()
        or not np.isclose(np.linalg.norm(v), 1.0, atol=1e-5, rtol=0)
        for v in vectors.values()
    ):
        raise ValueError("Invalid or incomplete BGE vectors")

    matrix = encoders._semantic(docs, vectors, work)
    if matrix.shape != (len(docs), 3 * WIDTH) or not np.isfinite(matrix).all():
        raise ValueError("Invalid embedding matrix")
    with NamedTemporaryFile(dir=work) as stream:
        np.savez(stream, pair=docs.index.to_numpy(dtype=str), X=matrix)
        stream.flush()
        encoders._check_stop(work)
        os.link(stream.name, target)  # Atomic publication fails if another writer won.
    report = dict(
        pairs=len(docs),
        unique_texts=len(texts),
        pdfs=len(files),
        pdfs_with_text=len(pdf_text),
        sha256=encoders._digest(target),
        **errors,
    )
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text-model", type=Path)
    source.add_argument(
        "--cache-only", type=Path, help="Read a complete bge.sqlite without loading a model"
    )
    parser.add_argument("--device", default="cuda")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
