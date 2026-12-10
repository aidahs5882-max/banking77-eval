import sys
from types import SimpleNamespace

import pytest

from src import data


class FakeDataset:
    features = {"label": SimpleNamespace(names=["intent_a", "intent_b"])}

    def __init__(self):
        self.rows = [
            {"text": "a1", "label": 0},
            {"text": "a2", "label": 0},
            {"text": "a3", "label": 0},
            {"text": "b1", "label": 1},
        ]

    def __getitem__(self, key):
        return [row[key] for row in self.rows]

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)

    def select(self, indices):
        selected = FakeDataset()
        selected.rows = [self.rows[index] for index in indices]
        return selected


def test_limit_selects_a_deterministic_balanced_subset(monkeypatch):
    fake = FakeDataset()
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda name, split: fake),
    )

    rows, labels = data.load_split("test", limit=3)

    assert labels == ["intent_a", "intent_b"]
    assert [row["text"] for row in rows] == ["a1", "b1", "a2"]
    assert [row["label"] for row in rows] == ["intent_a", "intent_b", "intent_a"]


@pytest.mark.parametrize("split", ["validation", ""])
def test_rejects_unsupported_split(split):
    with pytest.raises(ValueError, match="split"):
        data.load_split(split)


def test_rejects_negative_limit():
    with pytest.raises(ValueError, match="limit"):
        data.load_split("test", limit=-1)
