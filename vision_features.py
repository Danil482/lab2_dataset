"""Index released post images and cache local DINOv2 embeddings."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from kairos_outreach.data import DATA_DIR, load_pairs


MODEL = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
POST_IMAGE_KINDS = {"post_image", "article_image", "celebration_image"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
CHUNK_SIZE = 512
BATCH_SIZE = 32


def index_post_images(data: Path) -> tuple[dict[tuple[str, str], set[str]], dict[str, int]]:
    # The release's post files have already been cut off before first contact.
    own_posts = set()
    for person in load_pairs(data)["person"].unique():
        path = data / "posts" / f"{person}.json"
        if not path.is_file():
            continue
        for post in json.loads(path.read_bytes())["posts"]:
            if (post.get("author") or {}).get("code") == person and post.get("urn"):
                own_posts.add((person, post["urn"]))

    images_by_post = defaultdict(set)
    sizes = {}
    with (data / "media" / "manifest.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            key = (item["author"], item["post"])
            if key not in own_posts or item["kind"] not in POST_IMAGE_KINDS or item["from_reshared_post"]:
                continue
            file = item["file"]
            relative = PurePosixPath(file)
            if relative.is_absolute() or len(relative.parts) != 2 or ".." in relative.parts:
                raise ValueError("An image path in the release manifest is outside the media layout.")
            if relative.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            images_by_post[key].add(file)
            sizes[file] = int(item["bytes"])
    return dict(images_by_post), sizes


def write_array(path: Path, values: np.ndarray) -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.save(handle, values, allow_pickle=False)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def image_embeddings(media: Path, sizes: dict[str, int], cache: Path, threads: int, device: str) -> np.ndarray:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import torch
    from torch.nn.functional import normalize
    from transformers import AutoImageProcessor, AutoModel

    files = sorted(sizes)
    if not files:
        raise ValueError("The manifest has no images linked to a recipient's own released posts.")
    fingerprint = sha256(f"{REVISION}:cls-l2:pil-exif-fp32:v1\n".encode())
    fingerprint.update("\n".join(files).encode())
    cache = cache / f"dinov2-{fingerprint.hexdigest()}"
    cache.mkdir(parents=True, exist_ok=True)
    missing, invalid = 0, 0
    for file in files:
        path = media / file
        if not path.is_file():
            missing += 1
        elif path.stat().st_size != sizes[file]:
            invalid += 1
    if missing or invalid:
        raise ValueError(f"Expected complete archive extraction: {missing:,} images missing and {invalid:,} with wrong sizes.")

    chunks = [(start, cache / f"{start:06}.npy") for start in range(0, len(files), CHUNK_SIZE)]
    if not all(path.is_file() for _, path in chunks):
        torch.set_num_threads(threads)
        device = ("mps" if torch.backends.mps.is_available() else "cpu") if device == "auto" else device
        processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
        model = AutoModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).eval().to(device)

        def prepare(file: str) -> np.ndarray | None:
            try:
                with Image.open(media / file) as raw:
                    # The first frame supplies the pixels for an animated image.
                    image = ImageOps.exif_transpose(raw).convert("RGB")
                    return processor(images=image, return_tensors="np")["pixel_values"][0]
            except (OSError, ValueError, Image.DecompressionBombError):
                return None

        print(f"Encoding {len(files):,} distinct post images on {device}.", flush=True)
        started = time.monotonic()
        with torch.inference_mode(), ThreadPoolExecutor(max_workers=threads) as workers:
            for start, path in chunks:
                if path.is_file():
                    continue
                block = files[start:start + CHUNK_SIZE]
                vectors = np.full((len(block), model.config.hidden_size), np.nan, dtype=np.float32)
                for offset in range(0, len(block), BATCH_SIZE):
                    batch = list(workers.map(prepare, block[offset:offset + BATCH_SIZE]))
                    decoded = [i for i, pixels in enumerate(batch) if pixels is not None]
                    if decoded:
                        inputs = torch.from_numpy(np.stack([batch[i] for i in decoded])).to(device)
                        cls = model(pixel_values=inputs).last_hidden_state[:, 0]
                        vectors[offset + np.asarray(decoded)] = normalize(cls, dim=1).cpu().numpy()
                write_array(path, vectors)
                print(f"DINOv2 images: {start + len(block):,}/{len(files):,} ({time.monotonic() - started:.0f}s this run)",
                      flush=True)

    result = np.concatenate([np.load(path, allow_pickle=False) for _, path in chunks])
    if len(result) != len(files):
        raise ValueError("Cached image embeddings have an unexpected number of rows.")
    return result


def person_image_vectors(data: Path, threads: int, device: str) -> tuple[pd.DataFrame, dict]:
    posts, sizes = index_post_images(data)
    vectors = image_embeddings(data / "media", sizes, data / ".feature-cache", threads, device)
    valid = np.isfinite(vectors).all(axis=1)
    by_file = {file: idx for idx, file in enumerate(sorted(sizes)) if valid[idx]}
    by_person = defaultdict(list)
    encoded_posts = 0
    for (person, _), files in posts.items():
        indices = [by_file[file] for file in sorted(files) if file in by_file]
        if indices:
            by_person[person].append(vectors[indices].mean(axis=0))
            encoded_posts += 1
    if not by_person:
        raise ValueError("No linked image could be decoded.")
    people = pd.DataFrame.from_dict({person: np.mean(items, axis=0) for person, items in by_person.items()},
                                   orient="index")
    summary = {"model": MODEL, "revision": REVISION, "embedding_dimensions": vectors.shape[1],
               "images_linked": len(sizes), "images_encoded": int(valid.sum()), "posts_encoded": encoded_posts,
               "people_with_images": len(people)}
    return people, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--archive-members", type=Path, help="write paths for 7-Zip and skip encoding")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least one")
    if args.archive_members:
        _, sizes = index_post_images(args.data)
        args.archive_members.write_text("".join(f"media/{file}\n" for file in sorted(sizes)), encoding="utf-8")
        print(f"Listed {len(sizes):,} images ({sum(sizes.values()) / 1e9:.2f} GB).")
    else:
        _, summary = person_image_vectors(args.data, args.threads, args.device)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
