"""The baseline the decision model has to beat.

TF-IDF counts words, weighted so that words appearing in nearly every query
count for little. Logistic regression then learns which words vote for which
intent. It has no idea what language means and no notion of word order:
"my card was declined" and "was my declined card" look identical to it.

That is exactly why it is the right control. It tells you how much the
decision model's understanding of context actually buys you.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

from src.data import load_split


def train_and_predict(test_limit: int | None = None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    started = time.perf_counter()
    train_rows, _ = load_split("train")
    test_rows, _ = load_split("test", limit=test_limit)
    loaded_at = time.perf_counter()

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000),
    )

    print(f"training on {len(train_rows)} queries")
    model.fit([r["text"] for r in train_rows], [r["label"] for r in train_rows])
    fitted_at = time.perf_counter()

    texts = [r["text"] for r in test_rows]
    probabilities = model.predict_proba(texts)
    classes = model.classes_
    finished_at = time.perf_counter()

    out = []
    for row, probs in zip(test_rows, probabilities):
        best = probs.argmax()
        out.append(
            {
                "text": row["text"],
                "true_label": row["label"],
                "pred_label": classes[best],
                "confidence": float(probs[best]),
            }
        )
    print(
        f"data load {loaded_at - started:.2f}s; fit {fitted_at - loaded_at:.2f}s; "
        f"predict {finished_at - fitted_at:.2f}s "
        f"({len(test_rows) / max(finished_at - fitted_at, 1e-9):.1f} queries/s)"
    )
    return out


def write(rows, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["text", "true_label", "pred_label", "confidence"],
            lineterminator="\n",
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "confidence": f"{r['confidence']:.6f}"})
    print(f"wrote {out_path}")


def write_sample(rows, out_path: Path, size: int = 20) -> None:
    rows_by_label = defaultdict(list)
    for row in rows:
        rows_by_label[row["true_label"]].append(row)

    sample = []
    offset = 0
    labels = sorted(rows_by_label)
    while len(sample) < size:
        added = False
        for label in labels:
            if offset < len(rows_by_label[label]):
                sample.append(rows_by_label[label][offset])
                added = True
                if len(sample) == size:
                    break
        if not added:
            break
        offset += 1
    write(sample, out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="test queries; 0 = all")
    parser.add_argument(
        "--out", type=Path, default=Path("data/baseline_predictions.csv")
    )
    parser.add_argument(
        "--sample-out",
        type=Path,
        default=Path("data/baseline_predictions_sample.csv"),
        help="write a small, shareable sample of the baseline predictions",
    )
    args = parser.parse_args()

    rows = train_and_predict(args.limit or None)
    write(rows, args.out)
    write_sample(rows, args.sample_out)
