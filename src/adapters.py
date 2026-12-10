"""Decision-model adapters for BANKING77_PREDICTOR.

The maths lives in pure functions at the top so it can be unit tested without
loading a model. The Hugging Face parts sit underneath and are only imported
when actually used.

Pick one:

    BANKING77_PREDICTOR=src.adapters:nearest_centroid
        Encodes the training split with ModernBERT, averages the embeddings of
        each intent into a centroid, and classifies by cosine similarity.
        Uses the same 10,003 training examples as the TF-IDF baseline, so the
        comparison is like for like. Runs on CPU.

    BANKING77_PREDICTOR=src.adapters:zero_shot
        Off-the-shelf zero-shot classification. Sees no training data, so it
        answers a different question from the baseline — if you report it,
        label the table accordingly. Slow: one pass per label per query.

    BANKING77_PREDICTOR=src.adapters:finetuned
        A checkpoint you fine-tuned yourself. Set BANKING77_MODEL to its path.
"""

from __future__ import annotations

import os
from pathlib import Path
from collections.abc import Sequence

import numpy as np

# ModernBERT sentence-embedding model used for the encoder adapters.
DEFAULT_MODEL = os.environ.get(
    "BANKING77_MODEL", "nomic-ai/modernbert-embed-base"
)
# Softmax temperature over cosine similarities. Lower = more confident.
# This knob directly moves the ECE you are measuring, so if you change it,
# say so in the README.
TEMPERATURE = float(os.environ.get("BANKING77_TEMPERATURE", "0.05"))


# --- pure functions, unit tested --------------------------------------------


def l2_normalise(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to unit length so dot product equals cosine similarity."""
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def build_centroids(
    embeddings: np.ndarray, labels: Sequence[str]
) -> tuple[list[str], np.ndarray]:
    """Average the embeddings of each label into one vector per label.

    Returns the label order and a matrix with one normalised centroid per row.
    """
    if len(embeddings) != len(labels):
        raise ValueError("embeddings and labels must have the same length")
    if len(labels) == 0:
        raise ValueError("cannot build centroids from an empty training set")

    order = sorted(set(labels))
    index = {label: i for i, label in enumerate(order)}

    sums = np.zeros((len(order), embeddings.shape[1]), dtype=np.float64)
    counts = np.zeros(len(order), dtype=np.float64)
    for vector, label in zip(embeddings, labels):
        sums[index[label]] += vector
        counts[index[label]] += 1

    return order, l2_normalise(sums / counts[:, None])


def classify(
    embedding: np.ndarray,
    order: Sequence[str],
    centroids: np.ndarray,
    temperature: float = TEMPERATURE,
) -> tuple[str, float]:
    """Nearest centroid by cosine similarity, with a softmax confidence."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    similarities = l2_normalise(embedding[None, :])[0] @ centroids.T
    scaled = similarities / temperature
    scaled -= scaled.max()  # keeps exp() from overflowing
    probabilities = np.exp(scaled)
    probabilities /= probabilities.sum()

    best = int(probabilities.argmax())
    return order[best], float(probabilities[best])


# --- model loading, cached ---------------------------------------------------

_encoder = None
_centroids: tuple[list[str], np.ndarray] | None = None


def _get_encoder():
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer

        print(f"loading encoder {DEFAULT_MODEL} (first call only)")
        _encoder = SentenceTransformer(DEFAULT_MODEL)
    return _encoder


CENTROID_CACHE = Path("data/centroids.npz")


def _get_centroids() -> tuple[list[str], np.ndarray]:
    """Build the centroids once and cache them on disk.

    Encoding 10,003 training queries takes minutes. Without the cache every
    run pays that cost again, including the 500-query pilot.
    Delete data/centroids.npz if you change the encoder or the training data.
    """
    global _centroids
    if _centroids is not None:
        return _centroids

    if CENTROID_CACHE.exists():
        cached = np.load(CENTROID_CACHE, allow_pickle=False)
        if str(cached["model"]) == DEFAULT_MODEL:
            _centroids = ([str(x) for x in cached["order"]], cached["centroids"])
            print(f"loaded centroids from {CENTROID_CACHE}")
            return _centroids
        print(f"{CENTROID_CACHE} was built with a different encoder, rebuilding")

    from src.data import load_split

    rows, _ = load_split("train")
    print(f"encoding {len(rows)} training queries to build centroids")
    embeddings = _get_encoder().encode(
        [r["text"] for r in rows], batch_size=64, show_progress_bar=True
    )
    order, centroids = build_centroids(
        np.asarray(embeddings), [r["label"] for r in rows]
    )

    CENTROID_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        CENTROID_CACHE,
        order=np.array(order),
        centroids=centroids,
        model=np.array(DEFAULT_MODEL),
    )
    print(f"cached centroids to {CENTROID_CACHE}")

    _centroids = (order, centroids)
    return _centroids


def nearest_centroid(text: str, labels: Sequence[str]) -> tuple[str, float]:
    order, centroids = _get_centroids()
    embedding = np.asarray(_get_encoder().encode([text])[0])
    return classify(embedding, order, centroids)


# --- alternatives ------------------------------------------------------------

_zero_shot_pipe = None


def zero_shot(text: str, labels: Sequence[str]) -> tuple[str, float]:
    """Off-the-shelf zero-shot classification. No training data is used."""
    global _zero_shot_pipe
    if _zero_shot_pipe is None:
        from transformers import pipeline

        _zero_shot_pipe = pipeline(
            "zero-shot-classification",
            model=os.environ.get(
                "BANKING77_ZEROSHOT_MODEL", "facebook/bart-large-mnli"
            ),
        )
    readable = [label.replace("_", " ") for label in labels]
    result = _zero_shot_pipe(text, candidate_labels=readable)
    best = readable.index(result["labels"][0])
    return labels[best], float(result["scores"][0])


_classifier = None


def finetuned(text: str, labels: Sequence[str]) -> tuple[str, float]:
    """A sequence-classification checkpoint you fine-tuned yourself."""
    global _classifier
    if _classifier is None:
        from transformers import pipeline

        path = os.environ.get("BANKING77_MODEL")
        if not path:
            raise RuntimeError("set BANKING77_MODEL to your fine-tuned checkpoint")
        _classifier = pipeline("text-classification", model=path, top_k=1)

    result = _classifier(text)[0]
    best = result[0] if isinstance(result, list) else result
    label = best["label"]
    if label not in labels:  # checkpoints often emit LABEL_17
        if label.startswith("LABEL_"):
            label = sorted(labels)[int(label.removeprefix("LABEL_"))]
        else:
            raise ValueError(f"checkpoint returned unknown label {label!r}")
    return label, float(best["score"])
