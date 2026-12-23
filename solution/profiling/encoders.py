"""Batch BGE-M3 text inputs and pool a person, a message and their interaction."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from .documents import Corpus

TEXT_TOKENS = 512
PDF_PAGES = 6


def _check_stop(work):
    if (work / "STOP").exists():
        raise SystemExit("STOP requested, completed encoder batches retained")


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _identity(folder, device):
    import torch
    import transformers

    files = {f.name: _digest(f) for f in sorted(folder.iterdir()) if f.is_file()}
    if not files:
        raise ValueError("Empty model folder")
    spec = [
        files,
        torch.__version__,
        transformers.__version__,
        str(device),
        _digest(Path(__file__)),
    ]
    return hashlib.sha256(json.dumps(spec).encode()).hexdigest()


def _unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def _write_cache(work, signature, texts, encode, width, batch_size):
    """Keep the original batch order, including texts used only for padding alignment."""
    items = sorted(texts - {""}, key=lambda t: (len(t), t))
    vectors = {}
    with closing(sqlite3.connect(work / "bge.sqlite")) as db:
        db.execute("CREATE TABLE features (key TEXT PRIMARY KEY, vec BLOB)")
        for start in range(0, len(items), batch_size):
            _check_stop(work)
            batch = items[start : start + batch_size]
            with db:
                for text, vector in zip(batch, encode(batch), strict=True):
                    v = np.asarray(vector, dtype=np.float32)
                    if v.shape != (width,) or not np.isfinite(v).all() or not v.any():
                        raise ValueError("Invalid BGE encoder output")
                    v = _unit(v)
                    key = f"{signature}:{hashlib.sha256(text.encode()).hexdigest()}"
                    db.execute("INSERT INTO features VALUES (?, ?)", (key, v.tobytes()))
                    vectors[text] = v
            if len(vectors) // 1000 > start // 1000 or len(vectors) == len(items):
                print(f"BGE {len(vectors)}/{len(items)}", flush=True)
    return vectors


def _pdf_files(data: Path, corpus: Corpus):
    """Keep only PDFs attached to posts in a released feed."""
    root = (data / "media").resolve()
    files = set()
    with (root / "manifest.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            relative = Path(row["file"])
            if relative.suffix.lower() != ".pdf":
                continue
            role = str(row.get("kind") or row.get("role") or row.get("type") or "").lower()
            if any(w in role for w in ("avatar", "logo", "profile", "author_picture")):
                continue
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid media filename")
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("Missing or out-of-bounds media")
            post = row.get("post") or row.get("post_urn") or row.get("urn")
            owners = corpus.post_owners.get(str(post))
            if owners and ("author" not in row or row["author"] in owners):
                files.add(path)
    return sorted(files)


def _extract_pdf_text(paths, work):
    if not paths:
        return {}, {}
    import pymupdf

    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
    texts, counts = {}, defaultdict(int)
    for path in paths:
        _check_stop(work)
        try:
            with pymupdf.open(path) as doc:
                text = " ".join(doc[i].get_text("text") for i in range(min(PDF_PAGES, len(doc))))
            text = " ".join(text.split())
            if text:
                texts[path] = text[:6000]
            else:
                counts["empty_pdf"] += 1
        except (RuntimeError, ValueError, OSError, pymupdf.mupdf.FzErrorBase):
            counts["unreadable_pdf"] += 1
    return texts, dict(counts)


def _encode_text(folder, texts, work, device, batch_size):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True).eval().to(device)
    if device.type == "cuda":
        model.half()

    @torch.inference_mode()
    def encode(batch):
        inputs = tokenizer(
            batch, padding=True, truncation=True, max_length=TEXT_TOKENS, return_tensors="pt"
        ).to(device)
        return model(**inputs).last_hidden_state[:, 0].float().cpu().numpy()

    return _write_cache(
        work, _identity(folder, device), texts, encode, model.config.hidden_size, batch_size
    )


def _semantic(docs, vectors, work):
    """Normalize each post pool before adding it to title and profile in float32."""
    width = len(next(iter(vectors.values())))
    empty = np.zeros(width, dtype=np.float32)
    matrix = np.empty((len(docs), width * 3), dtype=np.float32)
    for i, row in enumerate(docs.itertuples(index=False)):
        if i % 256 == 0:
            _check_stop(work)
        parts = [vectors.get(row.title), vectors.get(row.profile)]
        for field in ("own", "repost"):
            posts = [vectors[t] for t in getattr(row, field).splitlines() if t]
            if posts:
                parts.append(_unit(np.stack(posts).mean(axis=0)))
        person = _unit(sum((v for v in parts if v is not None), start=empty))
        offer = vectors.get(row.message, empty)
        matrix[i] = np.concatenate((person, offer, _unit(person * offer)))
    return matrix


def _texts(docs):
    texts = set()
    for col in ("title", "profile", "message", "template"):
        texts.update(docs[col])
    for col in ("own", "repost"):
        for feed in docs[col].unique():
            texts.update(feed.splitlines())
    return texts - {""}
