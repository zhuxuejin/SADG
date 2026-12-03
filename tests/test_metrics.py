import math

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score

from sadg.metrics import (compute_metrics, evaluate_predictions, expected_calibration_error,
                          fit_temperature, select_threshold, threshold_at_fpr)


def test_threshold_matches_exhaustive_tied_score_enumeration():
    rng = np.random.default_rng(17)
    for n in (2, 3, 17, 127):
        for _ in range(15):
            y = rng.integers(0, 2, n)
            p = rng.integers(0, 11, n) / 10
            candidates = np.r_[np.unique(p), np.nextafter(p.max(), np.inf)]
            expected = max(f1_score(y, p >= t, labels=[0, 1], average="macro", zero_division=0) for t in candidates)
            selected = select_threshold(y, p)
            actual = f1_score(y, p >= selected, labels=[0, 1], average="macro", zero_division=0)
            assert actual == pytest.approx(expected)


def test_confusion_metrics_match_sklearn():
    y = [0, 0, 0, 1, 1, 1, 1]
    p = np.array([.1, .8, .2, .4, .9, .55, .3])
    result = compute_metrics(y, p)
    assert result["confusion"] == {"tn": 2, "fp": 1, "fn": 2, "tp": 2}
    assert result["macro_precision"] == pytest.approx(precision_score(y, p >= .5, average="macro"))
    assert result["macro_recall"] == pytest.approx(recall_score(y, p >= .5, average="macro"))
    assert result["macro_f1"] == pytest.approx(f1_score(y, p >= .5, average="macro"))
    assert result["mcc"] == pytest.approx(matthews_corrcoef(y, p >= .5))


def test_single_class_rank_metrics_are_explicitly_undefined():
    result = compute_metrics([0, 0], [.1, .2])
    assert result["auroc"] is None and result["auprc"] is None
    assert "one class" in result["ranking_note"]
    assert result["tpr"] is None and result["mcc"] == 0


def test_low_fpr_threshold_is_conservative_with_ties_and_small_set():
    y = [0, 0, 0, 0, 0, 1, 1]
    p = [.9, .9, .8, .2, .1, .95, .85]
    for target in (0, .001, .01, .2, .4, .6, 1):
        threshold = threshold_at_fpr(y, p, target)
        assert compute_metrics(y, p, threshold)["fpr"] <= target + 1e-12
    # One false positive would be permitted, but the two tied negatives must
    # be excluded together, yielding zero instead of interpolating a fake rate.
    assert compute_metrics(y, p, threshold_at_fpr(y, p, .2))["fpr"] == 0
    assert compute_metrics(y, p, threshold_at_fpr(y, p, .4))["fpr"] == .4
    with pytest.raises(ValueError, match="benign"):
        threshold_at_fpr([1, 1], [.1, .2], .01)


def test_calibration_uses_positive_probability_equal_frequency_bins():
    assert expected_calibration_error([0, 1, 0, 1], [.1, .3, .7, .9], bins=2) == pytest.approx(.3)
    assert expected_calibration_error([0, 1], [.1, .9], bins=15) == pytest.approx(.1)
    y = np.array([0, 0, 1, 1])
    z = np.array([-8., 7., -6., 9.])
    temperature = fit_temperature(y, z)
    nll = lambda values: np.mean(np.logaddexp(0, values) - y * values)
    assert .01 <= temperature <= 100
    assert nll(z / temperature) <= nll(z)
    assert fit_temperature([0, 1], [0, 0]) == 1


def test_evaluation_is_validation_only_and_rejects_identity_leakage():
    validation = [{"apk_id": f"v{i}", "label": y, "logit": z}
                  for i, (y, z) in enumerate([(0, -2.), (0, .1), (1, .3), (1, 2.)])]
    test = [{"apk_id": f"t{i}", "label": y, "logit": z, "synthetic": True}
            for i, (y, z) in enumerate([(0, -.4), (1, 3.)])]
    result = evaluate_predictions(validation, test)
    changed_test = [dict(row, label=1 - row["label"]) for row in test]
    altered = evaluate_predictions(validation, changed_test)
    assert result["threshold"] == altered["threshold"]
    assert result["temperature"] == altered["temperature"]
    assert result["synthetic"] is True
    assert len(result["operating_points"]) == 2
    with pytest.raises(ValueError, match="overlap"):
        evaluate_predictions(validation, validation)
    with pytest.raises(ValueError, match="unique"):
        evaluate_predictions(validation, test + test)


@pytest.mark.parametrize("labels,values", [([], []), ([0], [.2, .3]), ([2], [.1]), ([1], [np.nan]), ([0], [1.1])])
def test_invalid_inputs_fail_explicitly(labels, values):
    with pytest.raises(ValueError):
        compute_metrics(labels, values)
