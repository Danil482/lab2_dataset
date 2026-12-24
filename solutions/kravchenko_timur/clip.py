import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageOps
from tokenizers import Tokenizer

REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"
URL = f"https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{REVISION}"
FILES = {
    "onnx/vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    "onnx/text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "preprocessor_config.json": "6f638fb9401a6d6296feff533ee7efe657b787c49f954f82f5906b36ef2a1b1f",
}


def prepare_model(cache):
    root = cache / "clip"
    root.mkdir(exist_ok=True, parents=True)
    for name, digest in FILES.items():
        path = root / Path(name).name
        if not path.exists():
            print(f"Downloading {name}", flush=True)
            with urlopen(f"{URL}/{name}", timeout=120) as response:
                body = response.read()
            if hashlib.sha256(body).hexdigest() != digest:
                raise ValueError(f"Unexpected download for {name}")
            path.write_bytes(body)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid model file: {path}")
    return root


def session(root, tower):
    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    return ort.InferenceSession(
        str(root / f"{tower}_model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
    )


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def encode_prompts(root, prompts):
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json")).compile()
    model = session(root, "text")
    vectors = []
    for prompt in prompts:
        ids = np.asarray([tokenizer.encode(prompt).ids], dtype=np.int64)
        vectors.append(model.run(None, {"input_ids": ids})[0])
    return unit(np.vstack(vectors))


def image_encoder(root, data):
    config = json.loads((root / "preprocessor_config.json").read_text())
    mean = np.array(config["image_mean"], dtype=np.float32)
    std = np.array(config["image_std"], dtype=np.float32)
    model = session(root, "vision")

    def encode(file):
        with Image.open(data / "media" / file) as image:
            image.draft("RGB", (448, 448))
            crop = ImageOps.fit(image.convert("RGB"), (224, 224), Image.Resampling.BICUBIC)
            pixels = (np.asarray(crop, dtype=np.float32) / 255 - mean) / std
        batch = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        vector = unit(model.run(None, {"pixel_values": batch})[0])[0]
        if not np.isfinite(vector).all():
            raise ValueError("Invalid image embedding")
        return vector

    return encode


def encode_images(root, data, files, threads):
    keys = {file: hashlib.sha256(file.encode()).digest() for file in sorted(set(files))}
    with closing(sqlite3.connect(root.parent / "images.sqlite3")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS embeddings (key BLOB PRIMARY KEY, vec BLOB)")
        vectors = {
            key: np.frombuffer(blob, "<f4")
            for key, blob in db.execute("SELECT key, vec FROM embeddings")
        }
        pending = [file for file, key in keys.items() if key not in vectors]
        print(f"Images: {len(keys):,} unique, {len(pending):,} to encode", flush=True)
        if pending:
            encode = image_encoder(root, data)
            with ThreadPoolExecutor(threads) as pool:
                for start in range(0, len(pending), 250):
                    batch = pending[start : start + 250]
                    with db:
                        for file, vector in zip(batch, pool.map(encode, batch)):
                            key = keys[file]
                            db.execute(
                                "INSERT INTO embeddings VALUES (?, ?)",
                                (key, vector.astype("<f4").tobytes()),
                            )
                            vectors[key] = vector
                    if start % 1000 == 750 or start + len(batch) == len(pending):
                        print(f"Encoded {start + len(batch):,}/{len(pending):,}", flush=True)
    return pd.DataFrame(np.stack([vectors[key] for key in keys.values()]), index=list(keys))
