"""Evaluation metrics for classification with confidence scores.

Everything here is a pure function: data in, number out. No model, no files,
no globals. That is what makes it testable, and the tests are what make this
file worth anything.
"""

from __future__ import annotations

from collections.abc import Sequence


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Share of predictions that match the true label."""
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"length mismatch: {len(y_true)} true labels vs {len(y_pred)} predictions"
        )
    if len(y_true) == 0:
        raise ValueError("cannot compute accuracy on an empty input")

    hits = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return hits / len(y_true)


def calibration_bins(
    confidences: Sequence[float],
    correct: Sequence[bool],
    n_bins: int = 10,
) -> list[dict]:
    """Group predictions by confidence and compare claim against reality.

    Each returned bin says: in this confidence band the model claimed
    `avg_confidence` and was actually right `accuracy` of the time. Where
    avg_confidence sits well above accuracy, the model is overconfident.

    Only non-empty bins are returned.
    """
    if len(confidences) != len(correct):
        raise ValueError(
            f"length mismatch: {len(confidences)} confidences vs {len(correct)} outcomes"
        )
    if len(confidences) == 0:
        raise ValueError("cannot compute calibration on an empty input")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    for c in confidences:
        if not 0.0 <= c <= 1.0:
            raise ValueError(f"confidence outside [0, 1]: {c}")

    buckets: dict[int, list[tuple[float, bool]]] = {}
    for c, ok in zip(confidences, correct):
        # confidence 1.0 would land one bin too high, so clamp it into the last
        index = min(int(c * n_bins), n_bins - 1)
        buckets.setdefault(index, []).append((c, bool(ok)))

    bins = []
    for index in sorted(buckets):
        items = buckets[index]
        n = len(items)
        bins.append(
            {
                "bin": index,
                "n": n,
                "avg_confidence": sum(c for c, _ in items) / n,
                "accuracy": sum(1 for _, ok in items if ok) / n,
            }
        )
    return bins


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool],
    n_bins: int = 10,
) -> float:
    """ECE: the calibration table above, summarised into one number.

    Weighted average gap between what the model claimed and how often it was
    right. 0.0 means perfectly calibrated. 1.0 means maximally wrong about
    itself: certain every time, wrong every time.
    """
    bins = calibration_bins(confidences, correct, n_bins)
    total = len(confidences)
    return sum(
        b["n"] / total * abs(b["avg_confidence"] - b["accuracy"]) for b in bins
    )


def per_class_accuracy(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> list[dict]:
    """Accuracy broken down by true label, worst first.

    The SQL in queries.sql does the same thing against the stored
    predictions. This version exists so the metric can be unit tested.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("length mismatch between true labels and predictions")
    if len(y_true) == 0:
        raise ValueError("cannot compute per-class accuracy on an empty input")

    by_label: dict[str, list[bool]] = {}
    for t, p in zip(y_true, y_pred):
        by_label.setdefault(t, []).append(t == p)

    rows = [
        {"label": label, "n": len(hits), "accuracy": sum(hits) / len(hits)}
        for label, hits in by_label.items()
    ]
    rows.sort(key=lambda r: (r["accuracy"], -r["n"]))
    return rows
