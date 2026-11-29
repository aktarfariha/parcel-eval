import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from parcel_eval import evaluate_leave_area_out, leave_area_out_splits


def test_each_area_is_held_out_exactly_once():
    areas = ["A", "A", "B", "C", "C", "C"]
    held_out = []
    for area, train, test in leave_area_out_splits(areas):
        held_out.append(area)
        assert set(train).isdisjoint(test)
        assert len(train) + len(test) == len(areas)
    assert held_out == ["A", "B", "C"]


def test_single_area_raises():
    with pytest.raises(ValueError):
        list(leave_area_out_splits(["A", "A"]))


def test_evaluate_returns_one_result_per_area():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = np.where(X[:, 0] > 0, "crop", "pond")
    areas = np.repeat(["A", "B", "C"], 20)
    results = evaluate_leave_area_out(
        lambda: RandomForestClassifier(n_estimators=20, random_state=0), X, y, areas
    )
    assert [r["held_out_area"] for r in results] == ["A", "B", "C"]
    for r in results:
        assert 0.0 <= r["accuracy"] <= 1.0
        assert r["gain"] == pytest.approx(r["accuracy"] - r["baseline_accuracy"])
