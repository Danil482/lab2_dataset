"""Local MiniLM embeddings, without external inference or labels."""

from pathlib import Path
import re
import json
import numpy as np
from kairos_outreach.data import DATA_DIR, load_pairs, load_profile
from tokenizers import Tokenizer
import onnxruntime as rt

ROOT = Path("results/ml")
rt.disable_telemetry_events()
options = rt.SessionOptions()
options.intra_op_num_threads = 5
options.log_severity_level = 3
engine = rt.InferenceSession(
    str(ROOT / "model_qint8_arm64.onnx"), options, providers=["CPUExecutionProvider"]
)
tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
tok.enable_padding()
tok.enable_truncation(max_length=96)


def clean(s):
    return " ".join(re.sub(r"⟨[^⟩]+⟩|https?://\S+", " ", s or "").split())


def encode(strings):
    unique = sorted(set(strings) - {""}, key=lambda s: (len(s), s))
    out = {"": np.zeros(384, dtype=np.float32)}
    for start in range(0, len(unique), 32):
        keys = unique[start : start + 32]
        batch = tok.encode_batch(keys)
        ids = np.array([b.ids for b in batch], dtype=np.int64)
        mask = np.array([b.attention_mask for b in batch], dtype=np.int64)
        h = engine.run(
            None, dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
        )[0]
        v = (h * mask[:, :, None].astype("f")).sum(1)
        out.update(zip(keys, v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)))
        if start % 1600 == 0:
            print(start, len(unique), flush=True)
    return np.stack([out[s] for s in strings])


pairs = load_pairs()
people = sorted(pairs.person.unique())
bios, posts = [], []
for a in people:
    p = load_profile(a) if a.startswith("AUTHOR_") else {}
    skills = " ".join(s.get("name") or "" for s in (p.get("skills") or [])[:12])
    bios.append(clean(" ".join([p.get("headline") or "", skills, p.get("summary") or ""])))
    feed = json.loads((DATA_DIR / "posts" / (a + ".json")).read_text())["posts"] if p else []
    own = [q for q in feed if (q.get("author") or {}).get("code") == a and q.get("text")]
    own.sort(key=lambda q: q.get("postedDateTimestamp") or 0, reverse=True)
    posts.append(" ".join(clean(q["text"])[:150] for q in own[:3]).strip())
messages = {}
for line in (DATA_DIR / "sequences.jsonl").read_text().splitlines():
    d = json.loads(line)
    messages[d["pair"]] = clean(
        " ".join((s.get("subject") or "") + " " + (s.get("text") or "") for s in d["steps"])
    )
msg = [messages[k] for k in pairs.pair]
np.savez(
    ROOT / "vectors.npz",
    person=people,
    pair=pairs.pair.tolist(),
    bio=encode(bios),
    post=encode(posts),
    msg=encode(msg),
    bios=bios,
    posts=posts,
    messages=msg,
)
