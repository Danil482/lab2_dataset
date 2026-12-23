"""Verify the official core volumes before extracting them locally."""
from getpass import getpass
import hashlib
from pathlib import Path
import tempfile

import multivolumefile
import py7zr

# Core volumes from the course download page, in order.
VOLUMES = [
    (10737418240, "dfcbd7ded48ba8508e2f5d86d9bf4fefc2c45d5725e925dad0abbf8600be0e5c"),
    (10737418240, "ef4c54de78f545f09288ba7060e4216964a89db3bf81876a33354cf980af1e23"),
    (9563143576, "34639aea6188a9e803d3964671d7936097a6a91cda980a3decd83507b16e9fc5"),
]


def verify(folder):
    problems = []
    for i, (size, _) in enumerate(VOLUMES, 1):
        path = folder / f"lab2_core.7z.{i:03}"
        if not path.is_file():
            problems.append(f"{path} missing")
        elif path.stat().st_size != size:
            problems.append(f"{path} {path.stat().st_size:,} of {size:,} bytes")
    if problems:
        raise SystemExit("\n".join(problems))
    for i, (_, expected) in enumerate(VOLUMES, 1):
        path = folder / f"lab2_core.7z.{i:03}"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise SystemExit(f"SHA-256 mismatch for {path}")
        print(f"{path} SHA-256 OK", flush=True)


def extract(folder, target, password):
    # Limit the volume reader to exactly the three verified files.
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "lab2_core.7z"
        for i in range(1, 4):
            path = folder / f"lab2_core.7z.{i:03}"
            (base.parent / path.name).symlink_to(path.resolve())
        with multivolumefile.open(base, "rb") as stream:
            with py7zr.SevenZipFile(stream, mode="r", password=password) as archive:
                archive.extractall(path=target)


if __name__ == "__main__":
    folder = Path("data/archives")
    verify(folder)
    if Path("data/pairs.csv").exists():
        raise SystemExit("data/pairs.csv already exists, skipping extraction")
    password = next((p.read_text().strip() for p in (Path(".password"), Path(".password."))
                     if p.is_file()), None)
    extract(folder, Path("data"), password or getpass("Archive password: "))
