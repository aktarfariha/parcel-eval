import pytest

from parcel_eval import accuracy, class_counts, gain_over_baseline, majority_baseline


def test_perfect_predictions_score_one():
    assert accuracy(["crop", "pond"], ["crop", "pond"]) == 1.0


def test_accuracy_counts_matches():
    assert accuracy(["crop", "crop", "pond", "home"], ["crop", "pond", "pond", "crop"]) == 0.5


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        accuracy(["crop"], ["crop", "pond"])


def test_majority_baseline_uses_most_common_label():
    y = ["crop"] * 7 + ["pond"] * 2 + ["home"]
    label, acc = majority_baseline(y)
    assert label == "crop"
    assert acc == pytest.approx(0.7)


def test_gain_over_baseline_matches_86_vs_70_example():
    # 100 parcels: 70 crop fields, 30 other. The model gets 86 right.
    y_true = ["crop"] * 70 + ["other"] * 30
    y_pred = ["crop"] * 70 + ["other"] * 16 + ["crop"] * 14
    result = gain_over_baseline(y_true, y_pred)
    assert result["accuracy"] == pytest.approx(0.86)
    assert result["baseline_accuracy"] == pytest.approx(0.70)
    assert result["gain"] == pytest.approx(0.16)


def test_class_counts_sorted_most_common_first():
    assert list(class_counts(["a", "b", "b"]).items()) == [("b", 2), ("a", 1)]
