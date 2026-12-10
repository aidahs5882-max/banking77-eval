"""Load predictions into SQLite, run the analysis queries, plot calibration."""

from __future__ import annotations

import argparse
import csv
import math
import re
import sqlite3
from pathlib import Path

from src.evaluation import calibration_bins, expected_calibration_error

QUERIES_PATH = Path(__file__).with_name("queries.sql")
REQUIRED_FIELDS = {"text", "true_label", "pred_label", "confidence"}


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no CSV header")
        missing = REQUIRED_FIELDS.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    for r in rows:
        try:
            confidence = float(r["confidence"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid confidence in {path}: {r['confidence']!r}"
            ) from exc
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"confidence outside [0, 1] in {path}: {r['confidence']!r}"
            )
        if not r["text"] or not r["true_label"] or not r["pred_label"]:
            raise ValueError(f"{path} contains an empty text or label")
        r["confidence"] = confidence
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


def to_sqlite(rows: list[dict], db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute(
        """CREATE TABLE IF NOT EXISTS predictions (
               text       TEXT NOT NULL,
               true_label TEXT NOT NULL,
               pred_label TEXT NOT NULL,
               confidence REAL NOT NULL
           )"""
    )
    con.execute("DELETE FROM predictions")
    con.executemany(
        "INSERT INTO predictions VALUES (:text, :true_label, :pred_label, :confidence)",
        rows,
    )
    con.commit()
    return con


def compare_predictions(rows: list[dict], comparison_rows: list[dict]) -> dict:
    """Compare two result files only when they cover the same ordered examples."""
    examples = [(row["text"], row["true_label"]) for row in rows]
    comparison_examples = [
        (row["text"], row["true_label"]) for row in comparison_rows
    ]
    if examples != comparison_examples:
        raise ValueError(
            "comparison files must contain the same examples in the same order"
        )

    def summary(items: list[dict]) -> tuple[float, float]:
        correct = [row["true_label"] == row["pred_label"] for row in items]
        confidences = [row["confidence"] for row in items]
        return (
            sum(correct) / len(correct),
            expected_calibration_error(confidences, correct),
        )

    primary_accuracy, primary_ece = summary(rows)
    comparison_accuracy, comparison_ece = summary(comparison_rows)
    return {
        "n": len(rows),
        "accuracy": primary_accuracy,
        "comparison_accuracy": comparison_accuracy,
        "accuracy_delta": primary_accuracy - comparison_accuracy,
        "ece": primary_ece,
        "comparison_ece": comparison_ece,
        "ece_delta": primary_ece - comparison_ece,
    }


def named_queries(path: Path = QUERIES_PATH) -> dict[str, str]:
    """Split queries.sql on its `-- name:` markers."""
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"^--\s*name:\s*(\w+)\s*$", text, flags=re.MULTILINE)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def show(con: sqlite3.Connection, name: str, sql: str, max_rows: int = 15) -> None:
    cur = con.execute(sql)
    headers = [d[0] for d in cur.description]
    rows = cur.fetchall()

    print(f"\n### {name}  ({len(rows)} rows)")
    if not rows:
        print("  (none)")
        return

    widths = [
        min(60, max(len(h), *(len(str(r[i])) for r in rows)))
        for i, h in enumerate(headers)
    ]
    print("  " + "  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  " + "  ".join("-" * w for w in widths))
    for r in rows[:max_rows]:
        print("  " + "  ".join(str(v)[:w].ljust(w) for v, w in zip(r, widths)))


def plot_calibration(rows: list[dict], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = calibration_bins(
        [r["confidence"] for r in rows],
        [r["true_label"] == r["pred_label"] for r in rows],
    )

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="grey",
            label="perfect calibration")
    xs = [b["avg_confidence"] for b in bins]
    ys = [b["accuracy"] for b in bins]
    ns = [b["n"] for b in bins]
    biggest = max(ns)

    ax.plot(xs, ys, linewidth=1, color="tab:blue", zorder=2)
    # marker area in proportion to how many predictions the point rests on,
    # so a bin holding two cases cannot masquerade as a trend
    ax.scatter(
        xs, ys,
        s=[30 + 320 * (n / biggest) for n in ns],
        color="tab:blue", alpha=0.75, zorder=3, label="model (point size = n)",
    )
    for x, y, n in zip(xs, ys, ns):
        ax.annotate(f"n={n}", (x, y), textcoords="offset points",
                    xytext=(0, -16), ha="center", fontsize=7, color="dimgrey")
    ax.set_xlabel("average confidence claimed")
    ax.set_ylabel("accuracy actually achieved")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Reliability diagram")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\nwrote {out_path}")


def main(
    predictions: Path,
    db: Path,
    plot: Path | None,
    compare: Path | None = None,
) -> None:
    rows = load_csv(predictions)
    con = to_sqlite(rows, db)

    try:
        for name, sql in named_queries().items():
            show(con, name, sql)

        ece = expected_calibration_error(
            [r["confidence"] for r in rows],
            [r["true_label"] == r["pred_label"] for r in rows],
        )
        print(f"\n### expected calibration error\n  ECE = {ece:.4f}")

        if compare is not None:
            result = compare_predictions(rows, load_csv(compare))
            print(
                f"\n### comparison with {compare} ({result['n']} shared examples)"
                f"\n  accuracy: {result['accuracy']:.4f} vs "
                f"{result['comparison_accuracy']:.4f} "
                f"(delta {result['accuracy_delta']:+.4f})"
                f"\n  ECE:      {result['ece']:.4f} vs "
                f"{result['comparison_ece']:.4f} "
                f"(delta {result['ece_delta']:+.4f})"
            )

        if plot is not None:
            plot_calibration(rows, plot)
    finally:
        con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="?",
                        default=Path("data/predictions.csv"))
    parser.add_argument("--db", type=Path, default=Path("data/predictions.db"))
    parser.add_argument("--plot", type=Path, default=Path("reports/calibration.png"))
    parser.add_argument(
        "--compare",
        type=Path,
        help="compare against another prediction CSV on the same ordered examples",
    )
    args = parser.parse_args()

    main(args.predictions, args.db, args.plot, args.compare)
