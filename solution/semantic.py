import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
import pandas as pd
from tokenizers import Tokenizer


def encoder_file(folder, filename, digest):
    path = folder / Path(filename).name
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected MiniLM file: {path}")
        return path
    revision = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    base_url = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve"
    with urlopen(f"{base_url}/{revision}/{filename}", timeout=90) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Unexpected MiniLM download: {filename}")
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)
    return path


def load_encoder(folder):
    tokenizer_path = encoder_file(
        folder, "tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
    )
    model_path = encoder_file(
        folder, "onnx/model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=96)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 5
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    return tokenizer, session


def encode(text, tokenizer, session):
    cleaned = text.str.replace(r"⟨[^⟩]*⟩", " ", regex=True).str.replace(r"\s+", " ", regex=True)
    indices, unique = pd.factorize(cleaned.str.strip())
    vectors = np.zeros((len(unique), 384), dtype=np.float32)
    order = np.argsort(unique.str.len().to_numpy())
    for i in range(0, len(order), 32):
        ids = order[i:i+32]
        batch = tokenizer.encode_batch(unique[ids].tolist())
        tokens = np.array([item.ids for item in batch], dtype=np.int64)
        mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
        inputs = {
            "input_ids": tokens,
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(tokens),
        }
        hidden = session.run(None, inputs)[0]
        pooled = (hidden * mask[:, :, None].astype(np.float32)).sum(axis=1)
        lengths = np.linalg.norm(pooled, axis=1, keepdims=True)
        vectors[ids] = pooled / np.maximum(lengths, 1e-8)
    vectors[unique == ""] = 0
    return vectors[indices]


def relevance(pairs, profiles, messages):
    cosine = np.einsum("ij,ij->i", profiles, messages)
    valid = (profiles != 0).any(axis=1) & (messages != 0).any(axis=1)
    values = pd.Series(cosine, index=pairs.index).where(valid)
    out = pd.DataFrame(index=pairs.index)
    out["similarity"] = values
    by_person = values.groupby(pairs.person)
    out["relative"] = values - by_person.transform("mean")
    out["best"] = values - by_person.transform("max")
    return out
