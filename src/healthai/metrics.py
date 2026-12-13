"""Evaluation helpers: probability-based metrics, bootstrap CIs, validation thresholds."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

POINT_METRICS = {
    "accuracy": lambda y, p, t: accuracy_score(y, p >= t),
    "precision": lambda y, p, t: precision_score(y, p >= t, zero_division=0),
    "recall": lambda y, p, t: recall_score(y, p >= t, zero_division=0),
    "f1": lambda y, p, t: f1_score(y, p >= t, zero_division=0),
    # Ranking metrics use probabilities, never hard labels (audit flag A2).
    "roc_auc": lambda y, p, t: roc_auc_score(y, p),
    "pr_auc": lambda y, p, t: average_precision_score(y, p),
}


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    """Point estimates of the standard binary metrics at a given threshold."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    return {name: float(fn(y_true, y_prob, threshold)) for name, fn in POINT_METRICS.items()}


def bootstrap_ci(y_true, y_prob, threshold: float = 0.5, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap confidence intervals over test-set resamples.

    Resamples where only one class is present are skipped, since AUC is undefined there.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    draws: dict[str, list[float]] = {k: [] for k in POINT_METRICS}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        for name, fn in POINT_METRICS.items():
            draws[name].append(fn(y_true[idx], y_prob[idx], threshold))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: (float(np.percentile(v, lo)), float(np.percentile(v, hi))) for k, v in draws.items()}


def report(y_true, y_prob, threshold: float = 0.5, n_boot: int = 1000, seed: int = 0) -> dict:
    """Point estimates plus 95% bootstrap CIs, in a JSON-friendly dict."""
    point = binary_metrics(y_true, y_prob, threshold)
    ci = bootstrap_ci(y_true, y_prob, threshold, n_boot=n_boot, seed=seed)
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "metrics": {k: {"value": point[k], "ci95": list(ci[k])} for k in point},
    }


def f1_optimal_threshold(y_true_val, y_prob_val) -> float:
    """Threshold maximising F1 on a *validation* set (never the test set; audit flag B3)."""
    precision, recall, thresholds = precision_recall_curve(y_true_val, y_prob_val)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    # precision_recall_curve returns one more (precision, recall) pair than thresholds.
    return float(thresholds[int(np.argmax(f1[:-1]))])


def format_report(name: str, rep: dict) -> str:
    """One-line-per-metric text summary."""
    lines = [f"{name} (n={rep['n']}, threshold={rep['threshold']:.3f})"]
    for k, v in rep["metrics"].items():
        lo, hi = v["ci95"]
        lines.append(f"  {k:<9} {v['value']:.3f}  [95% CI {lo:.3f}-{hi:.3f}]")
    return "\n".join(lines)
