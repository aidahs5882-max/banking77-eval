"""Load Banking77.

10,003 training and 3,080 test queries, 77 intents, single domain (banking),
CC-BY 4.0. Short texts, around 55-60 characters on average.
"""

from __future__ import annotations

from collections import defaultdict

DATASET = "PolyAI/banking77"


def load_split(split: str = "test", limit: int | None = None):
    """Return (rows, label_names).

    Each row is {"text": str, "label": str} with the label already resolved
    from its integer id to the intent name.
    """
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    if limit is not None and limit < 0:
        raise ValueError("limit must be zero or greater")

    from datasets import load_dataset  # imported here so tests do not need it

    ds = load_dataset(DATASET, split=split)
    label_names = ds.features["label"].names

    if limit and limit < len(ds):
        indices_by_label = defaultdict(list)
        for index, label_id in enumerate(ds["label"]):
            indices_by_label[label_id].append(index)

        selected = []
        offset = 0
        while len(selected) < limit:
            added = False
            for label_id in sorted(indices_by_label):
                indices = indices_by_label[label_id]
                if offset < len(indices):
                    selected.append(indices[offset])
                    added = True
                    if len(selected) == limit:
                        break
            if not added:
                break
            offset += 1
        ds = ds.select(selected)

    rows = [{"text": r["text"], "label": label_names[r["label"]]} for r in ds]
    return rows, label_names


if __name__ == "__main__":
    rows, names = load_split("test", limit=5)
    print(f"{len(names)} intents, first five: {names[:5]}")
    for r in rows:
        print(f"  {r['label']:<30} {r['text']}")
