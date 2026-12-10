import csv

import pytest

from src import predict


def configured_predictor(text, labels):
    return labels[0], 0.75


def test_load_predictor_resolves_explicit_adapter():
    assert predict.load_predictor("tests.test_predict:configured_predictor") is configured_predictor


def test_load_predictor_requires_explicit_adapter(monkeypatch):
    monkeypatch.delenv(predict.PREDICTOR_ENV, raising=False)
    with pytest.raises(RuntimeError, match="not configured"):
        predict.load_predictor()


@pytest.mark.parametrize(
    ("result", "error"),
    [
        (("unknown", 0.5), ValueError),
        (("a", float("nan")), ValueError),
        (("a", 1.1), ValueError),
        (("a", True), TypeError),
        (["a", 0.5], TypeError),
    ],
)
def test_prediction_output_is_validated(result, error):
    with pytest.raises(error):
        predict._validated_prediction(result, ["a", "b"])


def test_run_writes_validated_predictions(monkeypatch, tmp_path):
    monkeypatch.setattr(
        predict,
        "load_split",
        lambda split, limit: ([{"text": "sample", "label": "a"}], ["a", "b"]),
    )
    output = tmp_path / "predictions.csv"

    predict.run(limit=1, out_path=output, predictor=lambda text, labels: ("b", 0.75))

    with output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows == [
        {
            "text": "sample",
            "true_label": "a",
            "pred_label": "b",
            "confidence": "0.750000",
        }
    ]
