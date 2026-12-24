"""Local MiniLM text comparisons and the 15 personalization features."""

import numpy as np
import pandas as pd

from .relative import standardize

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def get_model(path):
    if path.is_dir() and (path / "model.safetensors").is_file():
        return path
    from huggingface_hub import snapshot_download

    files = [
        "config.json",
        "model.safetensors",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
    ]
    print("Downloading public MiniLM weights", flush=True)
    return snapshot_download(MODEL, revision=REVISION, allow_patterns=files, local_dir=path)


def local_vectors(text, model_dir):
    """Encode unique texts once. The integer indices never enter the model."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(
        str(model_dir), local_files_only=True, use_safetensors=True
    ).eval()
    result = {}
    with torch.inference_mode():
        for key in ("role", "posts", "message"):
            ids, texts = pd.factorize(text[key].str.slice(0, 900))
            print("Local MiniLM", key, len(texts), flush=True)
            vec = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
            order = sorted((i for i, t in enumerate(texts) if t), key=lambda j: len(texts[j]))
            for start in range(0, len(order), 48):
                if start and start % 1200 == 0:
                    print(key, start, "/", len(order), flush=True)
                group = order[start : start + 48]
                batch = tok(
                    texts[group].tolist(),
                    padding=True,
                    truncation=True,
                    max_length=96,
                    return_tensors="pt",
                )
                mask = batch["attention_mask"].unsqueeze(2)
                embedding = (model(**batch).last_hidden_state * mask).sum(1)
                vec[group] = torch.nn.functional.normalize(embedding, dim=1).numpy()
            result[key] = vec[ids]
    return result


def interests(text, docs, model_dir):
    """Compare this message with the person's work and own recent posts."""
    text = text.reset_index(drop=True)
    docs = docs.reset_index(drop=True)
    lead = text.role
    text["role"] = (docs.now + " " + docs.skill).str.strip()
    text["role"] = text.role.where(text.role != "", lead)
    vectors = local_vectors(text, model_dir)

    def cosine(left, right):
        # MiniLM already returns unit vectors. Missing text has no similarity.
        a, b = vectors[left], vectors[right]
        known = a.any(axis=1) & b.any(axis=1)
        return np.where(known, (a * b).sum(axis=1), np.nan)

    result = pd.DataFrame(
        {
            "message_job": cosine("message", "role"),
            "message_posts": cosine("message", "posts"),
            "job_posts": cosine("role", "posts"),
        }
    )
    result["posts_minus_job"] = result.message_posts - result.message_job

    # A topic counts only when both the offer and the recipient mention it.
    topics = {
        "hiring": r"recruit\w*|hiring|talent|staffing|hr",
        "sales": r"sales|revenue|prospect\w*|leads?|outreach",
        "marketing": r"marketing|brand\w*|advertis\w*|content|seo",
        "tech": r"software|data|ai|cloud|engineer\w*|automat\w*",
        "finance": r"financ\w*|invest\w*|funding|capital|bank\w*",
    }
    person = text.role + " " + text.posts
    for topic, words in topics.items():
        pattern = r"\b(?:" + words + r")\b"
        result[topic] = (text.message.str.contains(pattern) & person.str.contains(pattern)).astype(
            float
        )
    return result


def personalized_features(data, docs, relative, train, model_dir):
    model_dir = get_model(model_dir)
    # Keep the original inference batches for reproducibility.
    test = data.keys.split == "test"
    parts = [interests(data.text[mask], docs[mask], model_dir) for mask in (~test, test)]
    matches = pd.concat(parts, ignore_index=True)
    # Fit the centering and scale on training people only.
    z = standardize(matches.iloc[:, :4], train, 0.10)
    features = pd.DataFrame(z, columns=matches.columns[:4])
    features[matches.columns[4:]] = matches.iloc[:, 4:]
    linkedin = data.numeric.invite + data.numeric.direct
    for name in ("message_job", "message_posts"):
        features[name + "_linkedin"] = features[name] * linkedin
        features[name + "_reach"] = features[name] * relative[:, 1]
        features[name + "_senior"] = features[name] * data.numeric.senior
    return features
