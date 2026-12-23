"""Build normalized multilingual E5 vectors and pair-level relevance scores in Colab."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODEL = "intfloat/multilingual-e5-base"
WIDTH = 768
LIMIT = 256
CHUNK = 1536


def read_texts(data):
    pairs = pd.read_csv(data / "pairs.csv", usecols=["pair", "person"])
    texts = []
    lookup = {}

    def register(s, prefix="passage: "):
        if not isinstance(s, str) or not s.strip():
            return -1
        doc = prefix + " ".join(s.split())
        if doc not in lookup:
            lookup[doc] = len(texts)
            texts.append(doc)
        return lookup[doc]

    profiles, posts, recent = {}, {}, {}
    for person in sorted(pairs.person.unique()):
        path = data / "authors" / f"{person}.json"
        if not path.exists():
            continue
        profile = json.loads(path.read_text())
        fields = [profile.get(key) for key in ("headline", "summary")]
        for pos in profile.get("fullPositions") or profile.get("position") or []:
            if isinstance(pos, dict):
                fields.extend(pos.get(key) for key in ("title", "description"))
        profiles[person] = [register(" ".join(s for s in fields if isinstance(s, str)))]
        path = data / "posts" / f"{person}.json"
        if not path.exists():
            continue
        feed = sorted(json.loads(path.read_text())["posts"],
                      key=lambda post: float(post.get("postedDateTimestamp") or 0), reverse=True)
        indices = [register(post.get("text")) for post in feed]
        posts[person] = [i for i in indices if i >= 0]
        recent[person] = posts[person][:5]

    first, messages = {}, {}
    with (data / "sequences.jsonl").open() as stream:
        for line in stream:
            if line.strip():
                seq = json.loads(line)
                ids = [register(" ".join(x for x in (step.get("subject"), step.get("text"))
                                         if isinstance(x, str)), "query: ") for step in seq["steps"]]
                first[seq["pair"]] = ids[:1]
                messages[seq["pair"]] = ids
    if set(pairs.pair) != set(messages):
        raise ValueError("Sequence keys differ from pair keys")
    return pairs, texts, dict(profile=profiles, posts=posts, recent_posts=recent,
                              first_message=first, messages=messages)


def encode(texts, folder):
    import torch
    import torch.nn.functional as F
    from huggingface_hub import model_info
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime")
    revision = model_info(MODEL).sha
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    model = AutoModel.from_pretrained(MODEL, revision=revision).eval().cuda().half()
    folder.mkdir(parents=True, exist_ok=True)
    vectors = np.empty((len(texts), WIDTH), dtype=np.float16)
    for start in range(0, len(texts), CHUNK):
        docs = texts[start:start + CHUNK]
        digest = hashlib.sha256(json.dumps([revision, LIMIT, docs], ensure_ascii=False).encode()).hexdigest()
        path = folder / f"{digest}.npy"
        if not path.exists():
            part = np.empty((len(docs), WIDTH), dtype=np.float16)
            order = sorted(range(len(docs)), key=lambda i: len(docs[i]))
            for begin in range(0, len(order), 32):
                idx = order[begin:begin + 32]
                inputs = tokenizer([docs[i] for i in idx], truncation=True, padding=True,
                                   max_length=LIMIT, return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    tokens = model(**inputs).last_hidden_state.float()
                    mask = inputs.attention_mask[..., None]
                    pooled = (tokens * mask).sum(1) / mask.sum(1)
                    part[idx] = F.normalize(pooled).cpu().numpy()
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, part)
            tmp.replace(path)
        vectors[start:start + len(docs)] = np.load(path, allow_pickle=False)
        print(f"E5 documents: {start + len(docs)}/{len(texts)}", flush=True)
    return vectors


def aggregate(keys, mappings, vectors):
    matrix = np.zeros((len(keys), WIDTH), dtype=np.float16)
    for key, rows in keys.groupby(keys, sort=False).groups.items():
        ids = [i for i in mappings.get(key, []) if i >= 0]
        if ids:
            mean = vectors[ids].mean(axis=0, dtype=np.float32)
            matrix[list(rows)] = mean / max(np.linalg.norm(mean), 1e-12)
    return matrix


def build(data, output):
    pairs, texts, groups = read_texts(Path(data))
    output = Path(output)
    vectors = encode(texts, output / "chunks")
    blocks = {}
    for block, mapping in groups.items():
        keys = pairs.pair if block in ("first_message", "messages") else pairs.person
        blocks[block] = aggregate(keys, mapping, vectors)
    scores = pairs[["pair"]].copy()
    for msg, short in (("first_message", "first"), ("messages", "all")):
        for name in ("profile", "posts", "recent_posts"):
            lhs, rhs = blocks[msg], blocks[name]
            cos = np.einsum("ij,ij->i", lhs, rhs, dtype=np.float32)
            cos[~lhs.any(1) | ~rhs.any(1)] = np.nan
            scores[f"cosine_{short}_{name}"] = cos
    archive = output / "embeddings.tmp.npz"
    np.savez(archive, pair=pairs.pair.to_numpy(dtype=str), **blocks)
    archive.replace(output / "embeddings.npz")
    tmp = output / "cosine.tmp.parquet"
    scores.to_parquet(tmp, index=False)
    tmp.replace(output / "cosine.parquet")
    print(json.dumps({"pairs": len(pairs), "unique_documents": len(texts),
                      "nonmissing": scores.count().to_dict()}))
