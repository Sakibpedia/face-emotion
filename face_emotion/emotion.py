"""Affective analytics helpers with uncertainty-first reporting."""

from __future__ import annotations

from collections import Counter

import numpy as np

LABELS = ("calm", "happy", "sad", "surprised", "neutral")

def softmax(logits) -> np.ndarray:
    z = np.asarray(logits, dtype=float)
    z = z - z.max()
    exp = np.exp(z)
    return exp / exp.sum()

def dominant(probs, labels=LABELS):
    """Return ``(label, confidence)`` for the highest probability."""
    p = np.asarray(probs, dtype=float)
    if p.ndim != 1 or len(p) != len(labels):
        raise ValueError("one probability per label is required")
    i = int(p.argmax())
    return labels[i], float(p[i])

def aggregate(predictions, labels=LABELS):
    """Count dominant labels across frames; never stores raw images."""
    counts = Counter(dominant(p, labels)[0] for p in predictions)
    total = sum(counts.values())
    return {label: round(counts.get(label, 0) / total, 4) if total else 0.0 for label in labels}
