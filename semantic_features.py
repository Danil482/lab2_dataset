"""Frozen multilingual E5 similarities, calculated locally from released text."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MAX_TOKENS = 192
BATCH_SIZE = 24
FIELDS = ("plan", "profile", "posts")
COLUMNS = ("e5_plan_profile_cosine", "e5_plan_posts_cosine")


def encode(texts: list[str], threads: int) -> np.ndarray:
    import os

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import torch
    from transformers import AutoModel, AutoTokenizer
    from torch.nn.functional import normalize

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).eval()
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    vectors = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    print(f"Encoding {len(texts):,} distinct documents with multilingual E5 on CPU.", flush=True)
    with torch.inference_mode():
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            tokens = tokenizer(
                ["query: " + texts[index] for index in batch], padding=True, truncation=True,
                max_length=MAX_TOKENS, return_tensors="pt",
            )
            embedded = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (embedded * mask).sum(dim=1) / mask.sum(dim=1)
            vectors[batch] = normalize(pooled, p=2, dim=1).cpu().numpy()
            if start % (BATCH_SIZE * 50) == 0:
                print(f"E5 documents: {start + len(batch):,}/{len(texts):,}", flush=True)
    return vectors


def semantic_matches(documents: pd.DataFrame, cache: Path, threads: int) -> pd.DataFrame:
    inputs = documents[list(FIELDS)]
    fingerprint = sha256(f"{REVISION}:{MAX_TOKENS}:query:v1".encode())
    fingerprint.update(pd.util.hash_pandas_object(inputs, index=False).to_numpy().tobytes())
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"e5-{fingerprint.hexdigest()}.npy"
    if target.is_file():
        return pd.DataFrame(np.load(target, allow_pickle=False), index=documents.index, columns=COLUMNS)

    distinct = {"": 0}
    indices = {}
    for field in FIELDS:
        indices[field] = np.asarray([distinct.setdefault(text, len(distinct)) for text in inputs[field]])
    values = np.full((len(inputs), len(COLUMNS)), np.nan, dtype=np.float32)
    if len(distinct) > 1:
        vectors = encode(list(distinct)[1:], threads)
        for column, field in enumerate(FIELDS[1:]):
            plan = indices["plan"]
            profile_or_posts = indices[field]
            available = (plan != 0) & (profile_or_posts != 0)
            values[available, column] = np.einsum(
                "ij,ij->i", vectors[plan[available] - 1], vectors[profile_or_posts[available] - 1],
            )
    with NamedTemporaryFile(dir=cache, suffix=".npy", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.save(handle, values, allow_pickle=False)
            handle.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return pd.DataFrame(values, index=documents.index, columns=COLUMNS)
