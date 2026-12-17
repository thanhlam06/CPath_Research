"""Evaluation metrics for WSI ISUP grading and selective/calibrated prediction.

Mandatory metrics:
    1. QWK: Quadratic Weighted Kappa
    2. Macro-F1: Macro-averaged F1 score
    3. ECE: Expected Calibration Error (15 bins, using Softmax max probability)
    4. AURC: Area Under Risk-Coverage Curve (sorting by Softmax confidence)
       + QWK at 80% coverage
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Quadratic Weighted Kappa safely."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) == 0:
        return 0.0
    if len(np.unique(y_true)) < 2 and len(np.unique(y_pred)) < 2:
        return 1.0 if np.array_equal(y_true, y_pred) else 0.0
    val = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    return 0.0 if np.isnan(val) else float(val)


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Macro-F1 score."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) == 0:
        return 0.0
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def compute_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width bins on max Softmax prob."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return 0.0

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(in_bin))
        if count > 0:
            avg_acc = float(np.mean(accuracies[in_bin]))
            avg_conf = float(np.mean(confidences[in_bin]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_aurc_and_qwk_at_coverage(
    y_true: np.ndarray,
    probs: np.ndarray,
    coverage_target: float = 0.80,
) -> tuple[float, float]:
    """Compute AURC (Area Under Risk-Coverage Curve) and QWK at target coverage.

    Samples are sorted in descending order of Softmax maximum probability (confidence).
    For k = 1..N:
        coverage(k) = k / N
        risk(k) = (1 / k) * sum_{i=1..k} 1[y_pred_(i) != y_true_(i)]
    AURC = (1 / N) * sum_{k=1..N} risk(k).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)

    # Stable sort descending by confidence
    order = np.argsort(-confidences, kind="mergesort")
    sorted_true = y_true[order]
    sorted_pred = predictions[order]
    errors = (sorted_pred != sorted_true).astype(np.float64)

    cum_errors = np.cumsum(errors)
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_errors / ks
    aurc = float(np.mean(risks))

    # QWK at top `coverage_target` most confident samples (default 80%)
    k_cov = max(2, int(round(coverage_target * n)))
    k_cov = min(k_cov, n)
    qwk_cov = compute_qwk(sorted_true[:k_cov], sorted_pred[:k_cov])
    return aurc, qwk_cov


def compute_all_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    ece_bins: int = 15,
    coverage_target: float = 0.80,
) -> Dict[str, float]:
    """Compute all mandatory evaluation metrics from ground-truth labels and raw logits."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = softmax_np(logits)
    y_pred = np.argmax(probs, axis=1)

    qwk = compute_qwk(y_true, y_pred)
    macro_f1 = compute_macro_f1(y_true, y_pred)
    ece = compute_ece(y_true, probs, n_bins=ece_bins)
    aurc, qwk_at_cov = compute_aurc_and_qwk_at_coverage(
        y_true, probs, coverage_target=coverage_target
    )
    acc = float(np.mean(y_pred == y_true)) if len(y_true) > 0 else 0.0

    return {
        "qwk": qwk,
        "macro_f1": macro_f1,
        "ece": ece,
        "aurc": aurc,
        "qwk_at_80": qwk_at_cov,
        "accuracy": acc,
    }
