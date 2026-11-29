"""Leave-area-out validation.

Parcels next to each other look alike, so a random train/test split lets a
model "remember" its neighbours and overstates accuracy. Holding out whole
areas tests whether the model works somewhere it has not seen.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Sequence
from typing import Callable

import numpy as np

from .metrics import accuracy, majority_baseline


def leave_area_out_splits(
    areas: Sequence[Hashable],
) -> Iterator[tuple[Hashable, np.ndarray, np.ndarray]]:
    """Yield (held_out_area, train_index, test_index) for each distinct area."""
    areas = np.asarray(areas)
    unique = list(dict.fromkeys(areas.tolist()))
    if len(unique) < 2:
        raise ValueError("leave-area-out validation needs at least two areas")
    for area in unique:
        test = np.flatnonzero(areas == area)
        train = np.flatnonzero(areas != area)
        yield area, train, test


def evaluate_leave_area_out(
    model_factory: Callable[[], object],
    X: np.ndarray,
    y: Sequence[Hashable],
    areas: Sequence[Hashable],
) -> list[dict]:
    """Train on all areas but one, test on the held-out area, for every area.

    ``model_factory`` must return a fresh model with ``fit`` and ``predict``
    methods (for example ``lambda: RandomForestClassifier(random_state=0)``).
    The baseline for each fold is the most common label in the *training* data,
    because that is the guess you could make without seeing the test area.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    results = []
    for area, train, test in leave_area_out_splits(areas):
        model = model_factory()
        model.fit(X[train], y[train])
        pred = model.predict(X[test])
        base_label, _ = majority_baseline(y[train].tolist())
        base_acc = accuracy(y[test].tolist(), [base_label] * len(test))
        acc = accuracy(y[test].tolist(), list(pred))
        results.append(
            {
                "held_out_area": area,
                "n_test": int(len(test)),
                "accuracy": acc,
                "baseline_label": base_label,
                "baseline_accuracy": base_acc,
                "gain": acc - base_acc,
            }
        )
    return results
