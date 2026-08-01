"""Tests for src/train.py.

Uses a small synthetic classification dataset (not the real preprocessed
churn data) so these run fast and independently of data/processed/*.csv -
they pin down the *contract* of each training/comparison function (fitted,
predictable, ranked correctly), not the real model's performance.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from xgboost import XGBClassifier

from src.train import (
    compare_models,
    train_decision_tree,
    train_logistic_regression,
    train_random_forest,
    train_xgboost,
    tune_xgboost,
)


@pytest.fixture
def synthetic_data():
    X, y = make_classification(
        n_samples=120,
        n_features=6,
        n_informative=4,
        weights=[0.7, 0.3],
        random_state=42,
    )
    return X, pd.Series(y)


@pytest.mark.parametrize(
    "train_fn",
    [train_logistic_regression, train_decision_tree, train_random_forest, train_xgboost],
)
def test_train_functions_return_fitted_predictable_model(synthetic_data, train_fn):
    X, y = synthetic_data
    model = train_fn(X, y)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    assert len(predictions) == len(y)
    assert set(predictions).issubset({0, 1})
    assert probabilities.shape == (len(y), 2)


def test_train_functions_use_random_state_42(synthetic_data):
    X, y = synthetic_data
    assert train_logistic_regression(X, y).random_state == 42
    assert train_decision_tree(X, y).random_state == 42
    assert train_random_forest(X, y).random_state == 42
    assert train_xgboost(X, y).get_params()["random_state"] == 42


def test_tune_xgboost_returns_fitted_xgboost_model(synthetic_data):
    X, y = synthetic_data
    model = tune_xgboost(X, y)

    assert isinstance(model, XGBClassifier)
    assert model.get_params()["random_state"] == 42
    predictions = model.predict(X)
    assert len(predictions) == len(y)


def test_compare_models_ranks_by_roc_auc_descending(synthetic_data):
    X, y = synthetic_data

    strong_model = train_random_forest(X, y)
    weak_model = DummyClassifier(strategy="stratified", random_state=42)
    weak_model.fit(X, y)

    comparison = compare_models(
        {"RandomForest": strong_model, "Dummy": weak_model}, X, y
    )

    assert list(comparison.columns) == [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ]
    assert comparison["roc_auc"].is_monotonic_decreasing
    # A real classifier fit on its own training data should clearly
    # out-rank a dummy stratified-guess baseline on ROC-AUC.
    assert comparison.iloc[0]["model"] == "RandomForest"
