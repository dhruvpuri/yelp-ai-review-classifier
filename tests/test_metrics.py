import numpy as np
import pytest

from yelp_metrics import metrics_from_predictions


def test_hand_computed_case():
    labels = np.array([0, 1, 2, 3, 4, 4])
    preds = np.array([0, 2, 2, 4, 4, 0])
    m = metrics_from_predictions(preds, labels)
    assert m["accuracy"] == pytest.approx(3 / 6)
    assert m["off_by_one_accuracy"] == pytest.approx(5 / 6)
    # per-class F1: 2/3, 0, 2/3, 0, 1/2
    assert m["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 0.5) / 5)
    assert m["confusion_matrix"][4] == [1, 0, 0, 0, 1]
    assert m["n"] == 6


def test_unanswered_prediction_counts_as_wrong_everywhere():
    labels = np.array([0, 1])
    preds = np.array([-1, 1])
    m = metrics_from_predictions(preds, labels)
    assert m["accuracy"] == 0.5
    assert m["off_by_one_accuracy"] == 0.5
