"""Prepare the two frozen E5 profile representations used by R4."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from kairos_outreach.data import DATA_DIR, load_campaigns

MODEL_DIR = Path(__file__).resolve().parent / "results" / "e5" / "model"
MODEL = "intfloat/multilingual-e5-small"


REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


FIELDS = ("pair", "person", "first_step", "first_channel", "lead_title", "split")


def clean(text):
    # Shared anonymisation tags should not create a match.
    return re.sub(r"⟨[^⟩]*⟩", " ", text or "").strip()


def document(*fields):
    return " ".join(clean(" ".join(x for x in fields if isinstance(x, str))).split())


def encode(texts, device="mps", length=128, batch=64):
    import torch
    from transformers import AutoModel, AutoTokenizer

    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, **options)
    model = AutoModel.from_pretrained(MODEL_DIR, use_safetensors=True, **options)
    dtype = torch.float32 if device == "cpu" else torch.float16
    model.eval().to(device, dtype=dtype)
    vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.inference_mode():
        for offset in range(0, len(order), batch):
            ids = order[offset:offset + batch]
            inputs = tokenizer([texts[i] for i in ids], padding=True, pad_to_multiple_of=16,
                               truncation=True, max_length=length, return_tensors="pt").to(device)
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            vectors[ids] = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise ValueError("Non-finite or invalid E5 vectors")
    return vectors


OUT = Path(__file__).resolve().parent / "results" / "round3" / "profile"


ANCHORS = {
    "marketing": "Marketing and brand strategy, advertising, digital growth and social media",
    "sales": "Sales management, account executives, customer acquisition and business development",
    "engineering": "Technical leadership, software engineering management and technology strategy",
    "founder": "Startup founder, entrepreneur, company owner and chief executive officer",
    "recruiting": "Recruitment, hiring, talent acquisition and human resource management",
    "operations": "Operations management, business processes, procurement and supply chain",
}


def profile_fields(p):
    def recency(job):
        start, end = job.get("start") or {}, job.get("end") or {}
        return (int(end.get("year") or 9999), int(end.get("month") or 0),
                int(start.get("year") or 0), int(start.get("month") or 0))

    jobs = sorted(p.get("fullPositions") or p.get("position") or [], key=recency, reverse=True)[:3]
    titles = [document(job.get("title"), job.get("companyIndustry")) for job in jobs]
    descriptions = [" ".join(document(job.get("description")).split()[:26]) for job in jobs]
    skills = [s.get("name") if isinstance(s, dict) else s for s in p.get("skills") or []]
    return (document(p.get("headline")), document(p.get("summary")), document(*skills),
            document(*titles, *descriptions))


def prepare(root, *, test_profiles_only=False):
    pairs = pd.read_csv(root / "pairs.csv", usecols=[*FIELDS, "campaign", "lead_industry"],
                        keep_default_na=False)
    pairs = pairs.loc[pairs.split.isin(["test"] if test_profiles_only else ["train", "val"])]
    if pairs.pair.duplicated().any():
        raise ValueError("Nonunique pairs")
    texts = {}

    def index(text, prefix="passage: "):
        return texts.setdefault(prefix + text, len(texts)) if text else None

    people = {}
    for person in pairs.person.unique():
        path = root / "authors" / f"{person}.json"
        p = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        people[person] = tuple(index(s) for s in profile_fields(p))
    if test_profiles_only:
        return [], people, [], list(texts)

    # Keep the original text list to preserve E5 batch order and padding.
    # Use only generic templates for the placebo, never another recipient's copy.
    templates = {}
    for campaign, steps in load_campaigns(root).items():
        for s in steps:
            text = document(s.get("subject_template"), s.get("body_template"))
            if text:
                templates.setdefault(s["channel"], []).append((campaign, text))

    lookup = {r.pair: r for r in pairs.itertuples()}
    contacts = {}
    with (root / "sequences.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            r = lookup.get(row["pair"])
            if r is None:
                continue
            steps = row["steps"]
            queries = [document(s.get("subject"), s.get("text")) for s in steps]
            exact = [q for q, s in zip(queries, steps)
                     if s["step"] == r.first_step and s["channel"] == r.first_channel]
            first = exact[0] if len(exact) == 1 else ""
            other = ""
            if first:
                pool = (t for c, t in templates.get(r.first_channel, [])
                        if c != r.campaign and t != first)
                other = min(pool, key=lambda t: (abs(len(t) - len(first)), t), default="")
            contacts[r.pair] = (index(first, "query: "),
                                [index(q, "query: ") for q in queries if q],
                                index(other, "query: "))
    rows = [(r.pair, r.person, index(document(r.lead_title, r.lead_industry)),
             *contacts[r.pair]) for r in lookup.values()]
    anchors = [index(text, "query: ") for text in ANCHORS.values()]
    return rows, people, anchors, list(texts)


def average(vectors, indices):
    present = [i for i in indices if i is not None]
    if present:
        mean = vectors[present].mean(axis=0)
        norm = np.linalg.norm(mean)
        if norm > 0:
            return mean / norm
    return None


def profile_means(people, vectors):
    return {p: mean for p, fields in people.items()
            if (mean := average(vectors, fields)) is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--test-profiles-only", action="store_true")
    args = parser.parse_args()
    _, people, _, texts = prepare(DATA_DIR, test_profiles_only=args.test_profiles_only)
    print(f"{len(texts)} distinct inputs. Encoding at 192 tokens.", flush=True)
    vectors = encode(texts, args.device, length=192)
    dest = OUT.parent / "profile_test" if args.test_profiles_only else OUT
    dest.mkdir(exist_ok=True, parents=True)
    profiles = profile_means(people, vectors)
    np.savez(dest / "embeddings.npz", person=np.asarray(list(profiles), dtype=str),
             vectors=np.stack(list(profiles.values())).astype(np.float32))
    skills = {p: fields[2] for p, fields in people.items() if fields[2] is not None}
    np.savez(dest / "skills.npz", person=np.asarray(list(skills), dtype=str),
             vectors=vectors[list(skills.values())].astype(np.float32))


if __name__ == "__main__":
    main()
