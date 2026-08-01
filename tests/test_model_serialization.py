"""Tests for model persistence (src/train.py's save_best_model / save_model_metadata).

Writes to pytest's tmp_path rather than the real models/ directory, so
these tests never overwrite the actual trained artifacts.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.train import save_best_model, save_model_metadata, train_random_forest


@pytest.fixture
def fitted_model():
    X, y = make_classification(n_samples=60, n_features=5, random_state=42)
    model = train_random_forest(X, np.asarray(y))
    return model, X, y


def test_save_best_model_round_trips_with_joblib(tmp_path, fitted_model):
    model, X, _ = fitted_model
    save_path = tmp_path / "best_model.pkl"

    save_best_model(model, save_path)

    assert save_path.exists()
    loaded_model = joblib.load(save_path)
    np.testing.assert_array_equal(loaded_model.predict(X), model.predict(X))


def test_save_best_model_creates_parent_directories(tmp_path, fitted_model):
    model, _, _ = fitted_model
    save_path = tmp_path / "nested" / "dir" / "best_model.pkl"

    save_best_model(model, save_path)

    assert save_path.exists()


def test_save_model_metadata_contains_required_fields(tmp_path, fitted_model):
    model, _, _ = fitted_model
    save_path = tmp_path / "model_metadata.json"
    metrics = {"accuracy": 0.9, "roc_auc": 0.95}
    feature_names = ["feature_0", "feature_1"]

    save_model_metadata("RandomForest", model, metrics, feature_names, save_path)

    assert save_path.exists()
    metadata = json.loads(save_path.read_text(encoding="utf-8"))

    assert metadata["algorithm"] == "RandomForest"
    assert metadata["evaluation_metrics"] == metrics
    assert metadata["selected_features"] == feature_names
    assert "parameters" in metadata
    assert "train_date" in metadata
    assert "sklearn_version" in metadata
    assert "xgboost_version" in metadata


def test_save_model_metadata_parameters_are_json_serializable(tmp_path, fitted_model):
    model, _, _ = fitted_model
    save_path = tmp_path / "model_metadata.json"

    # Would raise TypeError before writing if any parameter value (e.g. a
    # non-primitive sklearn object) were not made JSON-safe.
    save_model_metadata("RandomForest", model, {}, [], save_path)

    metadata = json.loads(save_path.read_text(encoding="utf-8"))
    assert isinstance(metadata["parameters"], dict)
