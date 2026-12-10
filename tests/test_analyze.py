import csv
import sqlite3

import pytest

from src.baseline import write_sample
from src.analyze import compare_predictions, load_csv, to_sqlite


def write_predictions(path, confidence="0.8"):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["text", "true_label", "pred_label", "confidence"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "text": "sample query",
                "true_label": "intent_a",
                "pred_label": "intent_a",
                "confidence": confidence,
            }
        )


@pytest.mark.parametrize("confidence", ["nan", "inf", "-0.1", "1.1", "missing"])
def test_load_csv_rejects_invalid_confidence(tmp_path, confidence):
    path = tmp_path / "predictions.csv"
    write_predictions(path, confidence)

    with pytest.raises(ValueError):
        load_csv(path)


def test_to_sqlite_preserves_other_tables(tmp_path):
    db_path = tmp_path / "predictions.db"
    with sqlite3.connect(db_path) as con:
        con.execute("CREATE TABLE notes (value TEXT)")
        con.execute("INSERT INTO notes VALUES ('keep me')")

    con = to_sqlite(
        [
            {
                "text": "sample query",
                "true_label": "intent_a",
                "pred_label": "intent_a",
                "confidence": 0.8,
            }
        ],
        db_path,
    )
    try:
        assert con.execute("SELECT value FROM notes").fetchone() == ("keep me",)
        assert con.execute("SELECT COUNT(*) FROM predictions").fetchone() == (1,)
    finally:
        con.close()


def test_compare_predictions_reports_accuracy_and_ece_deltas():
    model_rows = [
        {
            "text": "first",
            "true_label": "a",
            "pred_label": "a",
            "confidence": 0.8,
        },
        {
            "text": "second",
            "true_label": "b",
            "pred_label": "a",
            "confidence": 0.9,
        },
    ]
    baseline_rows = [
        {
            "text": "first",
            "true_label": "a",
            "pred_label": "a",
            "confidence": 0.8,
        },
        {
            "text": "second",
            "true_label": "b",
            "pred_label": "b",
            "confidence": 0.9,
        },
    ]

    result = compare_predictions(model_rows, baseline_rows)

    assert result["n"] == 2
    assert result["accuracy"] == 0.5
    assert result["comparison_accuracy"] == 1.0
    assert result["accuracy_delta"] == -0.5


def test_compare_predictions_rejects_different_examples():
    first = [
        {
            "text": "first",
            "true_label": "a",
            "pred_label": "a",
            "confidence": 0.8,
        }
    ]
    second = [
        {
            "text": "other",
            "true_label": "a",
            "pred_label": "a",
            "confidence": 0.8,
        }
    ]

    with pytest.raises(ValueError, match="same examples"):
        compare_predictions(first, second)


def test_baseline_sample_spreads_rows_across_labels(tmp_path):
    rows = [
        {
            "text": label,
            "true_label": label,
            "pred_label": label,
            "confidence": 0.8,
        }
        for label in ("b", "b", "a", "c")
    ]
    path = tmp_path / "sample.csv"

    write_sample(rows, path, size=3)

    with path.open(newline="", encoding="utf-8") as file:
        sample = list(csv.DictReader(file))
    assert {row["true_label"] for row in sample} == {"a", "b", "c"}
