"""Small synthetic checks for the split and message features."""

import csv
from types import SimpleNamespace

import pandas as pd
import pytest

from solution.predict import mask, read_split
from solution.profiling.features import _index_plan, _messages


@pytest.fixture
def release(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    with (src / "pairs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair", "person", "campaign", "split", "label", "lead_title"])
        writer.writerows(
            [
                ["p1", "x", "a", "train", 1, "a,b"],
                ["p2", "y", "a", "val", 0, "sales"],
                ["p3", "z", "a", "test", 1, "manager"],
                ["p4", "z", "b", "test", 0, "manager"],
            ]
        )
    return src


def test_mask_is_temporary_and_independent_of_holdout_labels(release, tmp_path):
    original = (release / "pairs.csv").read_bytes()
    target = tmp_path / "masked"
    target.mkdir()
    mask(release, target)
    assert (release / "pairs.csv").read_bytes() == original
    fit, rows = read_split(target)
    assert fit.label.to_dict() == {"p1": 1}
    assert list(rows.index) == ["p1", "p2", "p3", "p4"] and "label" not in rows
    assert rows.lead_title.iloc[0] == "a,b"
    with pytest.raises(ValueError, match="masked"):
        read_split(release)
    changed = pd.read_csv(release / "pairs.csv")
    changed.loc[changed.split.ne("train"), "label"] = 9
    changed.to_csv(release / "pairs.csv", index=False)
    other = tmp_path / "other"
    other.mkdir()
    mask(release, other)
    assert (target / "pairs.csv").read_bytes() == (other / "pairs.csv").read_bytes()


def test_refuse_person_across_splits(release, tmp_path):
    path = release / "pairs.csv"
    path.write_text(path.read_text().replace("p4,z", "p4,x"))
    target = tmp_path / "masked"
    target.mkdir()
    mask(release, target)
    with pytest.raises(ValueError, match="disjoint"):
        read_split(target)


def test_only_planned_text_contributes_to_first_contact():
    row = SimpleNamespace(first_step=1.0, first_channel="email", lead_title="sales manager")
    plan = _index_plan(
        [
            {"step": 1, "channel": "email", "branch": 0, "body_template": "Hello"},
            {"step": 1, "channel": "email", "branch": 1, "body_template": "Hello sales"},
        ]
    )
    steps = [
        {"step": 1, "channel": "email", "branch": 0, "text": "Hello sales"},
        {"step": 2, "channel": "email", "text": "manager"},
    ]
    assert _messages(row, steps, plan, {"manager"}) == {
        "msg_first_words": 2,
        "msg_first_added_share": 0.5,
        "msg_title_coverage": 1.0,
        "profile_title_coverage": 0.5,
    }
