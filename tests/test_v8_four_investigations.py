import numpy as np

from v8_four_investigations import metrics


def test_metrics_normalizes_binary_outcomes_before_scoring():
    result = metrics(
        np.array([1, 0, 1, 0]),
        np.array(["UP", "DOWN", "DOWN", "UP"]),
    )
    assert result["signals"] == 4
    assert result["correct"] == 2
    assert result["accuracy_pct"] == 50.0
    assert result["balanced_accuracy_pct"] == 50.0


def test_metrics_preserves_abstentions_and_coverage():
    result = metrics(
        np.array(["UP", "DOWN", "UP", "DOWN"]),
        np.array(["UP", "NO TRADE", "DOWN", "DOWN"]),
    )
    assert result["signals"] == 3
    assert result["correct"] == 2
    assert result["accuracy_pct"] == round(2 / 3 * 100, 3)
    assert result["coverage_pct"] == 75.0
