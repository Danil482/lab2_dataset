"""Synthetic release and local vectors only. No weights or external services."""

import hashlib
import io
import json
import sqlite3
import sys
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from solution import encode
from solution.profiling import encoders
from solution.profiling.documents import read_corpus


@pytest.fixture
def release(tmp_path):
    for subdir in ("posts", "authors", "campaigns", "media"):
        (tmp_path / subdir).mkdir()
    (tmp_path / "pairs.csv").write_text(
        "pair,person,campaign,lead_title\nb,AUTHOR_2,CAMPAIGN_1,\na,AUTHOR_1,CAMPAIGN_1,manager\n"
    )
    (tmp_path / "people.csv").write_text("person,has_profile\nAUTHOR_1,1\nAUTHOR_2,0\n")
    (tmp_path / "authors/AUTHOR_1.json").write_text(
        json.dumps(
            {
                "headline": "sales ⟨ORG_42⟩",
                "fullPositions": [{"title": "engineer"}],
                "skills": [{"name": "sales"}],
            }
        )
    )
    posts = [
        {"urn": i, "author": {"code": "AUTHOR_1"}, "text": f"post {i}", "postedDateTimestamp": i}
        for i in range(50)
    ]
    posts.append({"urn": "shared", "author": {"code": "AUTHOR_3"}, "text": "a\nrepost"})
    (tmp_path / "posts/AUTHOR_1.json").write_text(
        json.dumps({"author": "AUTHOR_1", "posts": posts})
    )
    (tmp_path / "sequences.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "pair": key,
                    "steps": [
                        {"subject": "hello", "text": "manager"},
                        {"text": "conditional", "branch": 1},
                    ],
                }
            )
            for key in ["a", "b"]
        )
    )
    (tmp_path / "campaigns/CAMPAIGN_1.json").write_text(
        json.dumps({"campaign": "CAMPAIGN_1", "steps": [{"text_template": "hello ⟨RECIPIENT⟩"}]})
    )
    media = tmp_path / "media"
    (media / "manifest.jsonl").write_text(json.dumps({"post": 1, "file": "example.pdf"}))
    import pymupdf

    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 50), "attachment only")
        pdf.save(media / "example.pdf")
    return tmp_path


@pytest.fixture
def cache(release):
    # Independent reference batches include the template and PDF, each exactly once.
    texts = {
        "manager",
        "sales ⟨ORG⟩\nengineer\nsales",
        "a repost",
        "hello manager\nconditional",
        "hello ⟨RECIPIENT⟩",
        "attachment only",
    } | {f"post {i}" for i in range(50)}
    order = sorted(texts, key=lambda t: (len(t), t))
    batches = []
    rng = np.random.default_rng(42)

    def fake(batch):
        batches.append(batch)
        return rng.standard_normal((len(batch), 1024), dtype=np.float32)

    vectors = encoders._write_cache(release, "a" * 64, texts, fake, 1024, encode.BATCH_SIZE)
    assert batches == [order[:48], order[48:]]
    return release / "bge.sqlite", vectors


def test_replay_preserves_bytes_and_does_not_load_weights(release, cache, monkeypatch):
    path, v = cache
    before = encoders._digest(path), path.stat().st_mtime_ns
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    work = release / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "solution.encode",
            "--data",
            str(release),
            "--work",
            str(work),
            "--cache-only",
            str(path),
        ],
    )
    encode.main()
    assert before == (encoders._digest(path), path.stat().st_mtime_ns)

    def unit(x):
        return x / float(np.linalg.norm(x))

    posts = np.stack([v[f"post {i}"] for i in reversed(range(50))])
    person = unit(
        v["manager"] + v["sales ⟨ORG⟩\nengineer\nsales"] + unit(posts.mean(0)) + unit(v["a repost"])
    )
    offer = v["hello manager\nconditional"]
    zero = np.zeros_like(offer)
    matrix = np.stack(
        [
            np.concatenate((zero, offer, zero * offer)),
            np.concatenate((person, offer, unit(person * offer))),
        ]
    )
    expected = io.BytesIO()
    np.savez(expected, pair=np.array(["b", "a"]), X=matrix)
    target = work / "embeddings.npz"
    assert target.read_bytes() == expected.getvalue()
    assert list(work.iterdir()) == [target]
    with pytest.raises(FileExistsError):
        encode.main()


def test_local_source_matches_replay(release, cache, monkeypatch):
    path, vectors = cache
    model = release / "model"
    model.mkdir()

    def local(folder, texts, work, device, batch_size):
        assert folder == model and device.type == "cpu"
        assert batch_size == 48 and texts == set(vectors)
        return vectors

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(device=lambda d: SimpleNamespace(type=d))
    )
    monkeypatch.setattr(encoders, "_encode_text", local)
    result = encode.run(release, release / "fresh", text_model=model, device="cpu")
    replay = encode.run(release, release / "replay", cache_only=path)
    assert result == replay and result["pdfs_with_text"] == 1


@pytest.mark.parametrize(
    "damage", ["missing_pdf", "extra", "signature", "malformed", "short", "nan", "norm"]
)
def test_invalid_cache_never_publishes(release, cache, damage):
    path, _ = cache
    pattern = "%:" + hashlib.sha256(b"attachment only").hexdigest()
    with closing(sqlite3.connect(path)) as db, db:
        if damage == "missing_pdf":
            db.execute("DELETE FROM features WHERE key LIKE ?", (pattern,))
        elif damage == "extra":
            db.execute(
                "INSERT INTO features SELECT substr(key,1,65)||?,vec FROM features LIMIT 1",
                ("b" * 64,),
            )
        elif damage in {"signature", "malformed"}:
            prefix = "b" * 64 if damage == "signature" else "bad"
            db.execute(
                "UPDATE features SET key=?||substr(key,65) WHERE key LIKE ?", (prefix, pattern)
            )
        else:
            vec = np.zeros(encode.WIDTH, dtype=np.float32)
            vec[0] = np.nan if damage == "nan" else 2.0
            blob = b"bad" if damage == "short" else vec.tobytes()
            db.execute("UPDATE features SET vec=? WHERE key LIKE ?", (blob, pattern))
    work = release / "invalid"
    with pytest.raises(ValueError):
        encode.run(release, work, cache_only=path)
    assert not (work / "embeddings.npz").exists()


def test_stop_and_exclusive_inputs(release, cache):
    path, _ = cache
    work = release / "stopped"
    work.mkdir()
    (work / "STOP").touch()
    with pytest.raises(SystemExit, match="STOP"):
        encode.run(release, work, cache_only=path)
    with pytest.raises(ValueError):
        encode.run(release, work, text_model=release, cache_only=path)
    with pytest.raises(ValueError):
        encode.run(release, work)


def test_pdf_ownership_and_bounds(release):
    media = release / "media"
    corpus = read_corpus(release)
    manifest = media / "manifest.jsonl"
    manifest.write_text(json.dumps({"post": 1, "author": "AUTHOR_2", "file": "example.pdf"}))
    assert encoders._pdf_files(release, corpus) == []
    manifest.write_text(json.dumps({"post": 1, "file": "../escape.pdf"}))
    with pytest.raises(ValueError, match="filename"):
        encoders._pdf_files(release, corpus)
