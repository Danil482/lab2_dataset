"""Render representative PDF pages locally for visual matching, including scans."""

from submission.clip4 import session, norm, mean, std, DATA_DIR
from pathlib import Path
import pypdfium2 as pdf
from PIL import Image, ImageOps
import numpy as np
import pandas as pd

root = Path("results/submission")
root.mkdir(exist_ok=True, parents=True)
from kairos_outreach.data import load_posts

m = pd.read_json(DATA_DIR / "media" / "manifest.jsonl", lines=True)
eligible = m[~m.from_reshared_post.astype(bool)].merge(
    load_posts().query("own")[["author", "post"]], on=["author", "post"]
)
original = eligible[eligible.kind.eq("post_document")][["author", "file"]].drop_duplicates()
m = m[m.kind.eq("post_document")].drop_duplicates(["author", "file"])
m = m.merge(original.assign(own=1), how="left", on=["author", "file"]).fillna({"own": 0})
np.savez(root / "original.npz", person=m.author.tolist(), own=m.own.to_numpy())
model = session("vision")
vectors = {}
pages = []
keys = []


def flush():
    if not keys:
        return
    emb = norm(model.run(None, {"pixel_values": np.stack(pages)})[0])
    for key, v in zip(keys, emb):
        vectors.setdefault(key, []).append(v)
    pages.clear()
    keys.clear()


for i, f in enumerate(m.file.unique()):
    doc = pdf.PdfDocument(DATA_DIR / "media" / f)
    for j in sorted({0, len(doc) // 2}):
        p = doc[j]
        bitmap = p.render(scale=336 / max(p.get_size()))
        im = ImageOps.pad(
            bitmap.to_pil().convert("RGB"),
            (224, 224),
            color="white",
            method=Image.Resampling.BICUBIC,
        )
        pages.append(((np.asarray(im, dtype="f") / 255 - mean) / std).transpose(2, 0, 1))
        keys.append(f)
        bitmap.close()
        p.close()
        if len(keys) == 24:
            flush()
    doc.close()
    if i % 200 == 0:
        print(i, flush=True)
flush()
print("files, visual pages", len(vectors), sum(map(len, vectors.values())))
np.savez(
    root / "rendered.npz",
    person=m.author.tolist(),
    vec=norm(np.stack([np.mean(vectors[k], axis=0) for k in m.file])),
)
