"""Run a configured decision-model adapter over Banking77."""

from __future__ import annotations

import argparse
import csv
import importlib
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path

from src.data import load_split

PREDICTOR_ENV = "BANKING77_PREDICTOR"
Predictor = Callable[[str, Sequence[str]], tuple[str, float]]


def predict_one(text: str, labels: Sequence[str]) -> tuple[str, float]:
    """Load the configured adapter and classify one query.

    Set BANKING77_PREDICTOR to ``package.module:function``. The callable must
    accept ``(text, labels)`` and return ``(predicted_label, confidence)``.
    """
    return load_predictor()(text, labels)


def load_predictor(spec: str | None = None) -> Predictor:
    """Resolve an explicit model adapter without guessing model imports."""
    spec = spec or os.environ.get(PREDICTOR_ENV)
    if not spec:
        raise RuntimeError(
            "The decision model is not configured. Set "
            f"{PREDICTOR_ENV}=package.module:function to an existing adapter; "
            "no model results can be produced until that source is available."
        )

    module_name, separator, function_name = spec.partition(":")
    if not separator or not module_name or not function_name or ":" in function_name:
        raise ValueError(
            f"Invalid {PREDICTOR_ENV} value {spec!r}; expected package.module:function"
        )

    module = importlib.import_module(module_name)
    predictor = getattr(module, function_name, None)
    if not callable(predictor):
        raise TypeError(f"Configured predictor {spec!r} is not callable")
    return predictor


def _validated_prediction(
    result: tuple[str, float], labels: Sequence[str]
) -> tuple[str, float]:
    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError("predictor must return a (label, confidence) tuple")
    pred_label, confidence = result
    if pred_label not in labels:
        raise ValueError(f"predictor returned unknown label: {pred_label!r}")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise TypeError("predictor confidence must be a number")
    confidence = float(confidence)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError(
            f"predictor confidence must be finite and in [0, 1]: {confidence}"
        )
    return pred_label, confidence


def run(
    limit: int | None,
    out_path: Path,
    predictor: Predictor | None = None,
) -> None:
    if predictor is None:
        predictor = load_predictor()
    rows, label_names = load_split("test", limit=limit)
    print(f"predicting {len(rows)} queries over {len(label_names)} intents")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["text", "true_label", "pred_label", "confidence"],
            lineterminator="\n",
        )
        writer.writeheader()

        for i, row in enumerate(rows, start=1):
            pred_label, confidence = _validated_prediction(
                predictor(row["text"], label_names), label_names
            )
            writer.writerow(
                {
                    "text": row["text"],
                    "true_label": row["label"],
                    "pred_label": pred_label,
                    "confidence": f"{confidence:.6f}",
                }
            )
            if i % 50 == 0:
                print(f"  {i}/{len(rows)}")

    print(f"wrote {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="how many test queries to run. Start at 500; pass 0 for all 3080.",
    )
    parser.add_argument("--out", type=Path, default=Path("data/predictions.csv"))
    args = parser.parse_args()

    try:
        predictor = load_predictor()
    except RuntimeError as exc:
        parser.error(str(exc))
    run(limit=args.limit or None, out_path=args.out, predictor=predictor)
