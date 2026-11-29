"""Accuracy metrics that are always reported next to a simple baseline.

A classifier that is right 86% of the time sounds strong, but if one class
makes up 70% of the labels, always guessing that class is already right 70%
of the time. These helpers make that comparison explicit.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence


def _check_same_length(y_true: Sequence, y_pred: Sequence) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true has {len(y_true)} labels but y_pred has {len(y_pred)}")
    if len(y_true) == 0:
        raise ValueError("cannot evaluate an empty set of labels")


def accuracy(y_true: Sequence[Hashable], y_pred: Sequence[Hashable]) -> float:
    """Share of predictions that match the true labels."""
    _check_same_length(y_true, y_pred)
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    return correct / len(y_true)


def class_counts(y: Sequence[Hashable]) -> dict:
    """Number of examples per label, most common first."""
    return dict(Counter(y).most_common())


def majority_baseline(y_true: Sequence[Hashable]) -> tuple[Hashable, float]:
    """Accuracy of always guessing the most common label.

    Returns the label and the accuracy that guess would get.
    """
    if len(y_true) == 0:
        raise ValueError("cannot compute a baseline for an empty set of labels")
    label, count = Counter(y_true).most_common(1)[0]
    return label, count / len(y_true)


def gain_over_baseline(y_true: Sequence[Hashable], y_pred: Sequence[Hashable]) -> dict:
    """Model accuracy, baseline accuracy and the difference between them."""
    acc = accuracy(y_true, y_pred)
    label, base = majority_baseline(y_true)
    return {
        "accuracy": acc,
        "baseline_label": label,
        "baseline_accuracy": base,
        "gain": acc - base,
    }
