"""Private, local CLIP encoding of original post images and campaign text."""

from pathlib import Path
import json, hashlib, time
from urllib.request import urlopen
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tokenizers import Tokenizer
import onnxruntime as rt
from kairos_outreach.data import DATA_DIR, load_posts
from concurrent.futures import ThreadPoolExecutor

root = Path("results/v4")
root.mkdir(exist_ok=True, parents=True)
base = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
for name, digest in {
    "preprocessor_config.json": "6f638fb9401a6d6296feff533ee7efe657b787c49f954f82f5906b36ef2a1b1f",
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "onnx/text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    "onnx/vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
}.items():
    f = root / Path(name).name
    if not f.exists():
        with urlopen(base + name, timeout=180) as response:
            f.write_bytes(response.read())
    if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
        raise ValueError(name)
rt.disable_telemetry_events()
opts = rt.SessionOptions()
opts.intra_op_num_threads = 6
opts.log_severity_level = 3


def session(name):
    return rt.InferenceSession(
        str(root / (name + "_model_quantized.onnx")), opts, providers=["CPUExecutionProvider"]
    )


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


cfg = json.loads((root / "preprocessor_config.json").read_text())
mean = np.array(cfg["image_mean"], dtype="f")
std = np.array(cfg["image_std"], dtype="f")


def read(name):
    try:
        with Image.open(DATA_DIR / "media" / name) as im:
            if min(im.size) < 64 or max(im.size) > 10 * min(im.size):
                return None
            x = ImageOps.fit(
                ImageOps.exif_transpose(im).convert("RGB"),
                (224, 224),
                method=Image.Resampling.BICUBIC,
            )
            return ((np.asarray(x, dtype="f") / 255 - mean) / std).transpose(2, 0, 1)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def images():
    manifest = pd.read_json(DATA_DIR / "media" / "manifest.jsonl", lines=True)
    posts = load_posts().query("own")
    keep = manifest[
        manifest.kind.isin(["post_image", "article_image", "document_cover", "celebration_image"])
        & ~manifest.from_reshared_post.astype(bool)
    ]
    keep = keep.merge(posts[["author", "post", "posted_at"]], on=["author", "post"])
    keep = (
        keep.sort_values(["posted_at", "bytes"], ascending=False)
        .drop_duplicates(["author", "post"])
        .drop_duplicates(["author", "file"])
    )
    keep = keep.groupby("author").head(2)
    files = keep.file.unique()
    print("authors, candidate images", keep.author.nunique(), len(files), flush=True)
    model = session("vision")
    vectors = {}
    start = time.time()
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(files), 16):
            keys = files[i : i + 16]
            usable = [(k, v) for k, v in zip(keys, pool.map(read, keys)) if v is not None]
            if usable:
                values = norm(
                    model.run(None, {"pixel_values": np.stack([v for _, v in usable])})[0]
                )
                vectors.update(zip([k for k, _ in usable], values))
            if i % 512 == 0:
                print(i, round(time.time() - start, 1), flush=True)
    keep = keep[keep.file.isin(vectors)]
    names = []
    values = []
    counts = []
    consistency = []
    for person, g in keep.groupby("author"):
        v = np.stack([vectors[k] for k in g.file])
        names.append(person)
        values.append(v.mean(0))
        counts.append(len(v))
        consistency.append(v[0] @ v[1] if len(v) > 1 else np.nan)
    print("usable", len(names), len(vectors), flush=True)
    np.savez(
        root / "images.npz",
        person=names,
        vec=norm(np.stack(values)),
        n=counts,
        similarity=consistency,
    )


def text():
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    tok.enable_truncation(max_length=77)
    tok.enable_padding(pad_id=49407, pad_token="<|endoftext|>")
    model = session("text")
    prompts = [
        "a business conference on stage",
        "a professional presentation slide",
        "a chart with data and statistics",
        "a group at a team event",
        "a product advertisement",
        "a job opening announcement",
        "a screenshot of software",
        "an outdoor landscape",
        "a certificate or award",
        "an infographic with text",
        "a trade show booth",
        "a company press release",
    ]
    data = []
    for sub in ["", "blind/"]:
        p = Path("results/v2") / sub
        x = pd.read_csv(p / "texts.csv", keep_default_na=False)
        x["pair"] = pd.read_csv(p / "table.csv", usecols=["pair"]).pair
        data.append(x)
    t = pd.concat(data).drop_duplicates("pair")
    docs = sorted(set(t.msg) - {""}, key=lambda k: (len(k), k)) + prompts
    store = {"": np.zeros(512, dtype="f")}
    for i in range(0, len(docs), 32):
        keys = docs[i : i + 32]
        ids = np.asarray([a.ids for a in tok.encode_batch(keys)], dtype=np.int64)
        store.update(zip(keys, norm(model.run(None, {"input_ids": ids})[0])))
    np.savez(
        root / "messages.npz",
        pair=t.pair.tolist(),
        vec=np.stack([store[k] for k in t.msg]),
        topics=np.stack([store[k] for k in prompts]),
    )


if __name__ == "__main__":
    images()
    text()
