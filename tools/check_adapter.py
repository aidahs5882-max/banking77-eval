"""Run the configured adapter over a handful of queries and show the result.

Do this before any long run. It catches a broken BANKING77_PREDICTOR, a model
that will not download, and labels coming back in the wrong form — in seconds
rather than after an hour of inference.

    BANKING77_PREDICTOR=src.adapters:nearest_centroid python tools/check_adapter.py
"""

from __future__ import annotations

import argparse
import time

from src.data import load_split
from src.predict import _validated_prediction, load_predictor


def main(n: int) -> None:
    predictor = load_predictor()
    rows, labels = load_split("test", limit=n)
    print(f"{len(labels)} intents, checking {len(rows)} queries\n")

    started = time.perf_counter()
    hits = 0
    for row in rows:
        pred_label, confidence = _validated_prediction(
            predictor(row["text"], labels), labels
        )
        correct = pred_label == row["label"]
        hits += correct
        mark = "ok  " if correct else "MISS"
        print(f"{mark} conf={confidence:.3f}  {row['text'][:60]}")
        print(f"      true={row['label']}  pred={pred_label}")

    elapsed = time.perf_counter() - started
    per_query = elapsed / max(len(rows), 1)
    print(f"\n{hits}/{len(rows)} correct")
    print(f"{per_query:.2f} s per query after warm-up")
    print(f"estimated full test split (3080): {per_query * 3080 / 60:.1f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", type=int, default=5, help="how many queries to check")
    main(parser.parse_args().n)
