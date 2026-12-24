import json

import numpy as np
import pandas as pd
from PIL import Image

from .clip import encode_images, encode_prompts, prepare_model, unit

PROMPTS = (
    "a corporate marketing advertisement with a company logo",
    "an infographic with a chart, text and numbers",
    "a presentation on stage at a business conference",
    "a colorful cartoon illustration",
    "a job opening announcement, we are hiring",
    "a photo from a vacation in nature",
    "a close up photo of a product",
    "a person speaking to the camera in a video",
    "a group photo of a team of coworkers in an office",
    "a software tutorial with a screenshot of a computer screen",
)


def inventory(data, people, own_posts):
    images, videos, covers = [], {}, {}
    with (data / "media" / "manifest.jsonl").open(encoding="utf-8") as source:
        for item in map(json.loads, source):
            if item["author"] not in people:
                continue
            key = item["author"], item["post"], item["from_reshared_post"]
            if item["kind"] == "post_image":
                images.append((key[0], key[1], item["file"]))
            elif item["kind"] == "video_poster":
                covers[key] = item["file"]
            elif item["kind"] == "post_video":
                videos[key] = item["file"], item["bytes"]
    rows = [
        (key[0], file, size, key[:2] in own_posts and not key[2], covers.get(key))
        for key, (file, size) in videos.items()
    ]
    photos = pd.DataFrame(images, columns=["person", "post", "file"])
    clips = pd.DataFrame(rows, columns=["person", "file", "bytes", "direct", "poster"])
    return photos.drop_duplicates().sort_values(["person", "file", "post"]), clips


def describe(path):
    with Image.open(path) as image:
        width, height = image.size
        image.draft("RGB", (96, 96))
        rgb = np.asarray(image.convert("RGB").resize((64, 64)), dtype=float) / 255
    gray = rgb.mean(axis=2)
    gradient = np.hypot(*np.gradient(gray))
    return {
        "aspect": np.log(width / height),
        "brightness": gray.mean(),
        "contrast": gray.std(),
        "color": np.ptp(rgb, axis=2).mean(),
        "edge": (gradient > 0.12).mean(),
        "flat": (gradient < 0.01).mean(),
    }


def cover_features(data, videos):
    stats = {file: describe(data / "media" / file) for file in videos.poster.dropna().unique()}
    posters = pd.DataFrame.from_dict(stats, orient="index")
    group = videos.join(posters, on="poster").groupby("person")
    features = group[list(posters)].mean()
    features["direct"] = np.log1p(group.direct.sum())
    features["shared"] = np.log1p(group.size() - group.direct.sum())
    features["size"] = np.log1p(group.bytes.median())
    return features


def photo_components(photos, vectors, train_people):
    files = pd.DataFrame(unit(vectors.loc[photos.file].to_numpy()), index=photos.index)
    posts = files.groupby([photos.person, photos.post]).mean()
    posts = pd.DataFrame(unit(posts.to_numpy()), index=posts.index)
    feeds = posts.groupby(level="person").mean()
    feeds = pd.DataFrame(unit(feeds.to_numpy()), index=feeds.index)
    sample = feeds.reindex(train_people).dropna().to_numpy(dtype=float)
    center = sample.mean(axis=0)
    x = sample - center
    _, basis = np.linalg.eigh(x.T @ x)
    return pd.DataFrame((feeds.to_numpy() - center) @ basis[:, -12:], index=feeds.index)


def media_features(data, train, score, own_posts, cache, threads):
    photos, videos = inventory(data, set(train.person) | set(score.person), own_posts)
    selected = videos.sort_values(["direct", "bytes", "file"], ascending=[False, True, True])
    selected = selected.drop_duplicates("person").dropna(subset=["poster"])
    root = prepare_model(cache)
    prompts = encode_prompts(root, PROMPTS)
    vectors = encode_images(root, data, set(photos.file) | set(selected.poster), threads)
    covers = cover_features(data, videos)
    posters = np.ascontiguousarray(unit(vectors.loc[selected.poster].to_numpy()))
    similarities = unit(posters) @ prompts.T
    topics = pd.DataFrame(
        similarities - similarities.mean(axis=1, keepdims=True), index=selected.person
    )
    components = photo_components(photos, vectors, train.person.unique())
    return covers, topics, components
