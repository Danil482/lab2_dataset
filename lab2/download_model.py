"""Download only the pinned public encoder weights; never download the dataset."""

import argparse
from huggingface_hub import snapshot_download
from lab2.data import OUT

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", default=str(OUT / "encoder"))
    args = p.parse_args()
    print(snapshot_download("sentence-transformers/all-MiniLM-L6-v2", revision=REVISION,
        cache_dir=args.cache_dir, allow_patterns=["*.json", "*.txt", "*.safetensors"]))


if __name__ == "__main__": main()
