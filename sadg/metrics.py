"""Binary detection metrics with validation-only operating-point selection.

All rates are fractions, not percentages. A sample is predicted malicious when
its *uncalibrated* sigmoid score is greater than or equal to the selected
threshold. Temperature scaling is used separately for calibration assessment.
"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score


def _vectors(y: Sequence[int], values: Sequence[float], *, probabilities: bool = True):
    labels = np.asarray(y)
    scores = np.asarray(values, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("Labels and scores must be one-dimensional arrays of equal length.")
    if len(labels) == 0:
        raise ValueError("At least one labelled prediction is required.")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be 0 (benign) or 1 (malware).")
    if not np.isfinite(scores).all():
        raise ValueError("Scores/logits must be finite.")
    if probabilities and ((scores < 0).any() or (scores > 1).any()):
        raise ValueError("Probability scores must lie in [0, 1].")
    return labels.astype(np.int64), scores


def _divide(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(
        np.asarray(numerator, dtype=np.float64), np.asarray(denominator, dtype=np.float64)
    )
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)


def select_threshold(y: Sequence[int], scores: Sequence[float]) -> float:
    """Maximize validation macro-F1 exactly in O(n log n), including score ties.

    Candidates are unique observed probabilities plus a threshold immediately
    above the maximum (predict-none). Both classes are always included in the
    macro average; undefined per-class F1 is zero. Equal optima choose the
    candidate closest to 0.5, then the larger threshold.
    """
    labels, values = _vectors(y, scores)
    order = np.argsort(-values, kind="stable")
    sorted_values, sorted_y = values[order], labels[order]
    # A tied score group is admitted together because the decision rule is >=.
    ends = np.r_[np.flatnonzero(sorted_values[:-1] != sorted_values[1:]), len(labels) - 1]
    tp = np.r_[0, np.cumsum(sorted_y)[ends]].astype(float)
    accepted = np.r_[0, ends + 1].astype(float)
    fp = accepted - tp
    fn = labels.sum() - tp
    tn = len(labels) - labels.sum() - fp
    macro_f1 = (_divide(2 * tp, 2 * tp + fp + fn) + _divide(2 * tn, 2 * tn + fp + fn)) / 2
    thresholds = np.r_[np.nextafter(sorted_values[0], np.inf), sorted_values[ends]]
    best = np.flatnonzero(np.isclose(macro_f1, macro_f1.max(), rtol=0, atol=1e-14))
    choice = min(best, key=lambda i: (abs(float(thresholds[i]) - .5), -float(thresholds[i])))
    return float(thresholds[choice])


def compute_metrics(y: Sequence[int], scores: Sequence[float], threshold: float = .5) -> dict[str, Any]:
    """Compute confusion-derived metrics and rank metrics for binary labels.

    Rank metrics are null for single-class samples, accompanied by an explicit
    explanation. MCC is zero if its denominator is zero (sklearn convention).
    """
    labels, values = _vectors(y, scores)
    if not math.isfinite(threshold):
        raise ValueError("Decision threshold must be finite.")
    predicted = values >= threshold
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    precision = [float(_divide(tn, tn + fn)), float(_divide(tp, tp + fp))]
    recall = [float(_divide(tn, tn + fp)), float(_divide(tp, tp + fn))]
    f1 = [float(_divide(2 * tn, 2 * tn + fp + fn)), float(_divide(2 * tp, 2 * tp + fp + fn))]
    denominator = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    result: dict[str, Any] = {
        "n": len(labels), "n_benign": tn + fp, "n_malware": tp + fn,
        "threshold": float(threshold), "accuracy": (tp + tn) / len(labels),
        "macro_precision": float(np.mean(precision)), "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)), "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "per_class": {
            "benign": {"precision": precision[0], "recall": recall[0], "f1": f1[0]},
            "malware": {"precision": precision[1], "recall": recall[1], "f1": f1[1]},
        },
        "fpr": fp / (tn + fp) if tn + fp else None,
        "tpr": tp / (tp + fn) if tp + fn else None,
    }
    if len(np.unique(labels)) == 2:
        result.update(auroc=float(roc_auc_score(labels, values)),
                      auprc=float(average_precision_score(labels, values)), ranking_note=None)
    else:
        result.update(auroc=None, auprc=None,
                      ranking_note="AUROC and AP are omitted because this evaluation set contains only one class.")
    return result


def fit_temperature(y: Sequence[int], logits: Sequence[float]) -> float:
    """Fit one positive temperature to validation binary NLL only.

    Optimization is bounded to [0.01, 100] for numerical stability.
    Never pass test labels to this function.
    """
    labels, values = _vectors(y, logits, probabilities=False)
    def objective(log_temperature):
        scaled = values / np.exp(log_temperature)
        return float(np.mean(np.logaddexp(0, scaled) - labels * scaled))
    if np.all(values == 0):
        return 1.0
    fitted = minimize_scalar(objective, bounds=(math.log(.01), math.log(100.)), method="bounded",
                             options={"xatol": 1e-10})
    if not fitted.success or not np.isfinite(fitted.fun):
        raise RuntimeError("Validation temperature fitting did not converge.")
    # Explicitly compare T=1 so calibration can never worsen validation NLL
    # through numerical optimizer error.
    candidates = [0.0, float(fitted.x), math.log(.01), math.log(100.)]
    return float(math.exp(min(candidates, key=objective)))


def expected_calibration_error(y: Sequence[int], probabilities: Sequence[float], bins: int = 15) -> float:
    """Positive-class ECE in equal-frequency bins (not confidence ECE).

    Sorted samples are divided into min(bins, n) groups whose sizes differ by
    at most one. Equal scores retain input order. This defines the handling of
    quantile ties without empty bins or changing the requested sample weights.
    """
    labels, values = _vectors(y, probabilities)
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("bins must be a positive integer.")
    order = np.argsort(values, kind="stable")
    groups = np.array_split(order, min(bins, len(labels)))
    return float(sum(len(ids) / len(labels) * abs(values[ids].mean() - labels[ids].mean()) for ids in groups))


def threshold_at_fpr(y: Sequence[int], scores: Sequence[float], target: float) -> float:
    """Most permissive validation threshold satisfying FPR <= target.

    The number of allowed false positives is floor(target * n_benign), with
    integer roundoff protection. A threshold just above the first forbidden
    negative score excludes that whole tie group. Targets below 1/n_benign
    therefore permit zero false positives; no interpolated ROC point is used.
    """
    labels, values = _vectors(y, scores)
    if not math.isfinite(target) or not 0 <= target <= 1:
        raise ValueError("target FPR must lie in [0, 1].")
    negatives = np.sort(values[labels == 0])[::-1]
    if not len(negatives):
        raise ValueError("FPR thresholds require at least one benign validation sample.")
    allowed = min(len(negatives), int(math.floor(target * len(negatives) + 1e-12)))
    if allowed == len(negatives):
        return 0.0
    return float(np.nextafter(negatives[allowed], np.inf))


def _read_rows(rows, role: str):
    rows = list(rows)
    if not rows:
        raise ValueError(f"{role} predictions are empty.")
    ids = [str(row["apk_id"]) for row in rows]
    if any(not identity for identity in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{role} predictions require nonempty, unique APK identities.")
    labels, logits = _vectors([row["label"] for row in rows], [row["logit"] for row in rows], probabilities=False)
    return rows, ids, labels, logits


def evaluate_predictions(validation_rows, test_rows) -> dict[str, Any]:
    """Select on validation, then evaluate untouched test predictions.

    Each row contains ``apk_id``, ``label`` and finite ``logit``. Duplicate or
    overlapping validation/test identities are rejected. Returned audit fields
    record sample identities, class counts, thresholds and calibration scope.
    """
    val_rows, val_ids, val_y, val_z = _read_rows(validation_rows, "Validation")
    test_rows, test_ids, test_y, test_z = _read_rows(test_rows, "Test")
    if set(val_ids) & set(test_ids):
        raise ValueError("Validation and test APK identities overlap: evaluation would leak labels.")
    val_p, test_p = expit(val_z), expit(test_z)
    threshold = select_threshold(val_y, val_p)
    temperature = fit_temperature(val_y, val_z)
    test_metrics = compute_metrics(test_y, test_p, threshold)
    test_metrics["ece"] = expected_calibration_error(test_y, expit(test_z / temperature))
    test_metrics["ece_uncalibrated"] = expected_calibration_error(test_y, test_p)
    test_metrics["nll_calibrated"] = float(np.mean(np.logaddexp(0, test_z / temperature) - test_y * test_z / temperature))
    operating = []
    for target in (.001, .01):
        if not np.any(val_y == 0):
            operating.append({"target_validation_fpr": target, "threshold": None,
                              "reason": "No benign validation samples; the FPR threshold is undefined."})
            continue
        op_threshold = threshold_at_fpr(val_y, val_p, target)
        val_metrics = compute_metrics(val_y, val_p, op_threshold)
        op_metrics = compute_metrics(test_y, test_p, op_threshold)
        operating.append({"target_validation_fpr": target, "threshold": op_threshold,
                          "validation_fpr": val_metrics["fpr"], "validation_tpr": val_metrics["tpr"],
                          "test_fpr": op_metrics["fpr"], "test_tpr": op_metrics["tpr"],
                          "test_confusion": op_metrics["confusion"]})
    synthetic = any(str(row.get("synthetic", "false")).lower() in ("true", "1", "yes")
                    for row in val_rows + test_rows)
    return {"threshold": threshold, "threshold_domain": "uncalibrated sigmoid probability; malware if >=",
            "temperature": temperature, "calibration_scope": "validation NLL fit; 15 equal-frequency test ECE bins",
            "metrics": test_metrics, "validation_metrics": compute_metrics(val_y, val_p, threshold),
            "operating_points": operating, "synthetic": synthetic,
            "audit": {"validation_apk_ids": val_ids, "test_apk_ids": test_ids,
                      "n_validation": len(val_y), "n_test": len(test_y),
                      "validation_benign": int((val_y == 0).sum()), "validation_malware": int(val_y.sum()),
                      "selection": "All decision thresholds and temperature selected using validation only."}}
