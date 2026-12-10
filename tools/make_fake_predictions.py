"""Generate a fake predictions file so the analysis pipeline can be tested
before the model is wired up.

Not part of the evaluation. It exists so you can run

    python tools/make_fake_predictions.py
    python -m src.analyze data/fake_predictions.csv --db data/fake.db --plot reports/fake_calibration.png

and confirm the SQL, the ECE and the plot all work, without waiting on a
model or a download. Delete it once the real pipeline runs.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

INTENTS = [
    "activate_my_card", "card_arrival", "card_not_working", "lost_or_stolen_card",
    "pin_blocked", "declined_card_payment", "exchange_rate", "top_up_failed",
    "transfer_timing", "verify_my_identity",
]

OUT = Path("data/fake_predictions.csv")


def main(n: int = 600, seed: int = 7) -> None:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        true_label = rng.choice(INTENTS)
        # deliberately overconfident: right ~70% of the time, but claims ~90%
        right = rng.random() < 0.70
        pred_label = true_label if right else rng.choice(
            [c for c in INTENTS if c != true_label]
        )
        confidence = min(1.0, max(0.0, rng.gauss(0.9, 0.08)))
        rows.append(
            {
                "text": f"fake query {i} about {true_label.replace('_', ' ')}",
                "true_label": true_label,
                "pred_label": pred_label,
                "confidence": f"{confidence:.6f}",
            }
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["text", "true_label", "pred_label", "confidence"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT} with {len(rows)} fake rows")


if __name__ == "__main__":
    main()
