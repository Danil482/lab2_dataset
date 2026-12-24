"""Download public model files only. No private inputs."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

path = Path("results/ml")
path.mkdir(exist_ok=True, parents=True)
base = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
for name, digest in [
    ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    (
        "onnx/model_qint8_arm64.onnx",
        "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474",
    ),
]:
    target = path / Path(name).name
    if not target.exists():
        with urlopen(base + name, timeout=120) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(name)
        target.write_bytes(payload)
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected local file: {target}")
    print("verified", target)
