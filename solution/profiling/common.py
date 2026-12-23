"""Small file helpers for private run directories."""

import hashlib
import json


def guard(root):
    if (root / "STOP").exists():
        raise SystemExit("STOP requested")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)
