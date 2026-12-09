"""Check an unpacked release: counts, the fixed split, and that every file it names is there.

    python -m kairos_outreach.check

It fails on the first broken rule and says which. A release that passes is the one the
baseline and the README numbers were computed on.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from kairos_outreach.data import DATA_DIR, load_pairs, load_people, release

EXPECTED = {"pairs": 27495, "replies": 647, "campaigns": 85, "people": 8914,
            "parts": {"train": (7131, 22129, 514), "val": (892, 2639, 59),
                      "test": (891, 2727, 74)}}


def fail(message: str) -> None:
    raise SystemExit(f"check failed: {message}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Check an unpacked release.")
    ap.add_argument("--data", default=DATA_DIR, help="unpacked release (default: data/)")
    args = ap.parse_args()
    root = release(args.data)

    pairs = load_pairs(root)
    people = load_people(root)
    split = json.loads((root / "split.json").read_text(encoding="utf-8"))
    if len(pairs) != EXPECTED["pairs"] or int(pairs["label"].sum()) != EXPECTED["replies"]:
        fail(f"{len(pairs):,} pairs and {int(pairs['label'].sum())} replies, expected "
             f"{EXPECTED['pairs']:,} and {EXPECTED['replies']}")
    if pairs["campaign"].nunique() != EXPECTED["campaigns"]:
        fail(f"{pairs['campaign'].nunique()} campaigns, expected {EXPECTED['campaigns']}")
    if len(people) != EXPECTED["people"] or set(people["person"]) != set(pairs["person"]):
        fail("people.csv and pairs.csv do not hold the same people")

    parts = pairs.groupby("person")["split"].nunique()
    if (parts > 1).any():
        fail(f"{int((parts > 1).sum())} people sit in more than one part")
    for part, (n_people, n_pairs, n_replies) in EXPECTED["parts"].items():
        rows = pairs[pairs["split"] == part]
        got = (rows["person"].nunique(), len(rows), int(rows["label"].sum()))
        if got != (n_people, n_pairs, n_replies):
            fail(f"{part}: {got} (people, pairs, replies), expected "
                 f"{(n_people, n_pairs, n_replies)}")
        if set(split["parts"][part]) != set(rows["person"]):
            fail(f"split.json and pairs.csv disagree on the {part} people")

    sequences = set()
    with (root / "sequences.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                sequences.add(json.loads(line)["pair"])
    if sequences != set(pairs["pair"]):
        fail("sequences.jsonl and pairs.csv do not hold the same pairs")
    if set(pairs["campaign"]) != {p.stem for p in (root / "campaigns").glob("CAMPAIGN_*.json")}:
        fail("campaigns/ and pairs.csv do not hold the same campaigns")

    authors = people[people["has_profile"] == 1]["person"]
    missing = [a for a in authors if not (root / "authors" / f"{a}.json").is_file()
               or not (root / "posts" / f"{a}.json").is_file()]
    if missing:
        fail(f"{len(missing)} people with a profile have no authors/ or posts/ file")

    kinds, absent, video_absent = Counter(), 0, 0
    with (root / "media" / "manifest.jsonl").open(encoding="utf-8") as fh:
        files = {json.loads(line)["file"] for line in fh if line.strip()}
    for name in files:
        if not (root / "media" / name).is_file():
            if name.lower().endswith((".mp4", ".mov", ".webm")):
                video_absent += 1
            else:
                absent += 1
        kinds[Path(name).suffix.lower()] += 1
    if absent:
        fail(f"{absent:,} media files of the core archive are missing")

    print(f"release ok: {len(pairs):,} pairs, {int(pairs['label'].sum())} replies, "
          f"{pairs['campaign'].nunique()} campaigns, {len(people):,} people, "
          f"{len(authors):,} profiles")
    for part in ("train", "val", "test"):
        rows = pairs[pairs["split"] == part]
        print(f"  {part:5} {rows['person'].nunique():,} people, {len(rows):,} pairs, "
              f"{int(rows['label'].sum())} replies")
    print(f"  media: {len(files):,} files" + (
        f", of them {video_absent:,} videos not unpacked (the video archive is optional)"
        if video_absent else ""))


if __name__ == "__main__":
    main()
