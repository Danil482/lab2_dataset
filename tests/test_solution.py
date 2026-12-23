import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from solution import run, clean


def fixture(root):
    for folder in ("authors", "posts"):
        (root / folder).mkdir()
    pairs, people, plans = [], [], []
    for i in range(160):
        person = f"AUTHOR_{i}"
        part = "train" if i < 120 else "val" if i < 140 else "test"
        people.append(dict(person=person, has_profile=int(i % 5 != 0)))
        if i % 5:
            profile = dict(headline="Sales lead", followers=i % 7)
            (root / "authors" / f"{person}.json").write_text(json.dumps(profile))
            post = dict(urn=str(i), author=dict(code=person), text="Product news!",
                        postedDateTimestamp=1000, contentType="post")
            (root / "posts" / f"{person}.json").write_text(
                json.dumps(dict(author=person, posts=[post])))
        for c in range(2):
            pair = f"P{i}_{c}"
            pairs.append(dict(pair=pair, person=person, campaign=f"C{c}", split=part,
                              label=int((i + c) % 4 == 0), first_channel="email",
                              first_step=1, lead_email="free", lead_industry="sales",
                              lead_title="Lead" if i % 2 else "Engineer", lead_country=""))
            plans.append(json.dumps(dict(pair=pair, steps=[
                dict(subject=None, text="Discuss sales?" if c else "Product demo")])))
    pd.DataFrame(pairs).to_csv(root / "pairs.csv", index=False)
    pd.DataFrame(people).to_csv(root / "people.csv", index=False)
    (root / "sequences.jsonl").write_text("\n".join(plans))


class RankingTest(unittest.TestCase):
    def test_strip_identifiers(self):
        self.assertEqual(clean("⟨RECIPIENT⟩ AUTHOR_17 sales").split(), ["sales"])

    def test_pipeline_and_test_label_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            result = run(root, root / "first")
            pred = root / "first/predictions/solution.csv"
            truth = pd.read_csv(root / "pairs.csv")
            self.assertCountEqual(pd.read_csv(pred).pair, truth[truth.split != "train"].pair)
            for split in ("val", "test"):
                subprocess.run([sys.executable, "evaluate.py", "--data", str(root),
                                "--split", split, "--predictions", str(pred)],
                               check=True, capture_output=True)
            test = truth.split == "test"
            truth.loc[test, "label"] = 1 - truth.loc[test, "label"]
            truth.to_csv(root / "pairs.csv", index=False)
            again = run(root, root / "second")
            self.assertEqual(result["winner"], again["winner"])
            self.assertEqual(result["validation"], again["validation"])
            self.assertEqual(pred.read_bytes(), (root / "second/predictions/solution.csv").read_bytes())
