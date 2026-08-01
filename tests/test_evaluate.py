"""Tests for src/evaluate.py.

Metrics are checked against small, hand-computable arrays; plotting
functions are checked for the side effect of writing a figure file, using
pytest's tmp_path so nothing is written into the real reports/figures/.
"""

import numpy as np
import pytest

from src.evaluate import (
    compute_classification_metrics,
    get_classification_report,
    get_confusion_matrix,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_precision_recall_curve,
    plot_roc_curve,
)


@pytest.fixture
def known_predictions():
    # 3 true positives, 1 false positive, 1 false negative, 3 true negatives.
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    y_proba = np.array([0.9, 0.8, 0.7, 0.4, 0.6, 0.3, 0.2, 0.1])
    return y_true, y_pred, y_proba


def test_compute_classification_metrics_matches_hand_computed_values(known_predictions):
    y_true, y_pred, y_proba = known_predictions
    metrics = compute_classification_metrics(y_true, y_pred, y_proba)

    assert metrics["accuracy"] == pytest.approx(6 / 8)
    assert metrics["precision"] == pytest.approx(3 / 4)
    assert metrics["recall"] == pytest.approx(3 / 4)
    assert metrics["f1"] == pytest.approx(0.75)
    assert set(metrics.keys()) == {"accuracy", "precision", "recall", "f1", "roc_auc"}


def test_get_confusion_matrix_counts_are_correct(known_predictions):
    y_true, y_pred, _ = known_predictions
    matrix = get_confusion_matrix(y_true, y_pred)

    # [[TN, FP], [FN, TP]]
    assert matrix.tolist() == [[3, 1], [1, 3]]


def test_get_classification_report_has_per_class_keys(known_predictions):
    y_true, y_pred, _ = known_predictions
    report = get_classification_report(y_true, y_pred)

    assert "0" in report
    assert "1" in report
    assert "accuracy" in report
    assert report["1"]["precision"] == pytest.approx(3 / 4)


def test_plot_confusion_matrix_saves_a_file(tmp_path, known_predictions):
    y_true, y_pred, _ = known_predictions
    save_path = tmp_path / "confusion_matrix.png"

    result_path = plot_confusion_matrix(y_true, y_pred, "TestModel", save_path)

    assert result_path == save_path
    assert save_path.exists()
    assert save_path.stat().st_size > 0


def test_plot_roc_curve_saves_a_file(tmp_path, known_predictions):
    y_true, _, y_proba = known_predictions
    save_path = tmp_path / "roc_curve.png"

    plot_roc_curve(y_true, y_proba, "TestModel", save_path)

    assert save_path.exists()
    assert save_path.stat().st_size > 0


def test_plot_precision_recall_curve_saves_a_file(tmp_path, known_predictions):
    y_true, _, y_proba = known_predictions
    save_path = tmp_path / "pr_curve.png"

    plot_precision_recall_curve(y_true, y_proba, "TestModel", save_path)

    assert save_path.exists()
    assert save_path.stat().st_size > 0


def test_plot_feature_importance_saves_a_file(tmp_path):
    class StubModel:
        feature_importances_ = np.array([0.1, 0.5, 0.4])

    save_path = tmp_path / "feature_importance.png"

    plot_feature_importance(
        StubModel(), ["feature_a", "feature_b", "feature_c"], save_path
    )

    assert save_path.exists()
    assert save_path.stat().st_size > 0
