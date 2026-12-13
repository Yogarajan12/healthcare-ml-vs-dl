import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from healthai import metrics


def _data(seed=0, n=300):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p = np.clip(0.35 * y + rng.uniform(0, 0.65, n), 0, 1)
    return y, p


def test_auc_uses_probabilities_not_labels():
    y, p = _data()
    m = metrics.binary_metrics(y, p)
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["roc_auc"] != pytest.approx(roc_auc_score(y, p >= 0.5))


def test_bootstrap_ci_brackets_point_estimate():
    y, p = _data()
    rep = metrics.report(y, p, n_boot=300)
    for name, v in rep["metrics"].items():
        lo, hi = v["ci95"]
        assert lo <= v["value"] <= hi, name
        assert hi - lo > 0, name


def test_threshold_is_valid_probability():
    y, p = _data()
    t = metrics.f1_optimal_threshold(y, p)
    assert 0.0 <= t <= 1.0
