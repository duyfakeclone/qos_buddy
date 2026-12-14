"""Unit tests for baseline models, severity estimator, and persistence."""

import os
import numpy as np
import pandas as pd
import pytest

from src.models.anomaly_detector import (
    IsolationForestAnomalyDetector,
    PCAReconstructionAnomalyDetector,
    StatisticalThresholdAnomalyDetector,
    SupervisedAnomalyDetector,
)
from src.models.classifier import RootCauseClassifier
from src.models.severity import HeuristicSeverityEstimator


@pytest.fixture
def synthetic_features():
    """Create synthetic feature dataset for testing models."""
    np.random.seed(42)
    n_normal = 80
    n_anom = 20

    # Normal features centered near 0
    X_norm = np.random.normal(0, 1, size=(n_normal, 8))
    # Anomalous features centered with strong shift
    X_anom = np.random.normal(5, 2, size=(n_anom, 8))

    X = np.vstack([X_norm, X_anom])
    y = np.array([0] * n_normal + [1] * n_anom)
    feature_names = [f"feat_{i}" for i in range(8)]
    df_X = pd.DataFrame(X, columns=feature_names)

    # Multiclass labels
    labels = ["Normal"] * n_normal + ["Jamming"] * 10 + ["Antenna_Failure"] * 10

    return df_X, y, labels


def test_statistical_threshold_detector(synthetic_features, tmp_path):
    """Test Statistical Threshold Outlier Voting detector and serialization."""
    df_X, y, _ = synthetic_features
    detector = StatisticalThresholdAnomalyDetector(k_iqr=2.5)
    detector.fit(df_X, y)

    scores = detector.predict_score(df_X)
    assert len(scores) == len(df_X)
    assert np.all(scores >= 0.0) and np.all(scores <= 1.0)
    # Anomalous samples should have higher scores than normal samples
    assert np.mean(scores[y == 1]) > np.mean(scores[y == 0])

    preds = detector.predict(df_X, threshold=0.10)
    assert len(preds) == len(df_X)

    # Test serialization
    save_file = os.path.join(tmp_path, "stat_detector.joblib")
    detector.save(save_file)
    loaded = StatisticalThresholdAnomalyDetector.load(save_file)
    assert np.allclose(detector.predict_score(df_X), loaded.predict_score(df_X))


def test_isolation_forest_detector(synthetic_features, tmp_path):
    """Test Isolation Forest detector and serialization."""
    df_X, y, _ = synthetic_features
    detector = IsolationForestAnomalyDetector(n_estimators=50, random_state=42)
    detector.fit(df_X)

    scores = detector.predict_score(df_X)
    assert len(scores) == len(df_X)
    assert np.mean(scores[y == 1]) > np.mean(scores[y == 0])

    save_file = os.path.join(tmp_path, "if_detector.joblib")
    detector.save(save_file)
    loaded = IsolationForestAnomalyDetector.load(save_file)
    assert np.allclose(detector.predict_score(df_X), loaded.predict_score(df_X))


def test_pca_reconstruction_detector(synthetic_features, tmp_path):
    """Test PCA Reconstruction Error detector and serialization."""
    df_X, y, _ = synthetic_features
    detector = PCAReconstructionAnomalyDetector(n_components=0.95, random_state=42)
    detector.fit(df_X, y)

    scores = detector.predict_score(df_X)
    assert len(scores) == len(df_X)
    assert np.mean(scores[y == 1]) > np.mean(scores[y == 0])

    save_file = os.path.join(tmp_path, "pca_detector.joblib")
    detector.save(save_file)
    loaded = PCAReconstructionAnomalyDetector.load(save_file)
    assert np.allclose(detector.predict_score(df_X), loaded.predict_score(df_X))


def test_supervised_anomaly_detector(synthetic_features, tmp_path):
    """Test Supervised LightGBM Anomaly Detector."""
    df_X, y, _ = synthetic_features
    detector = SupervisedAnomalyDetector(n_estimators=50, random_state=42)
    detector.fit(df_X, y)

    scores = detector.predict_score(df_X)
    assert len(scores) == len(df_X)
    assert np.mean(scores[y == 1]) > np.mean(scores[y == 0])

    save_file = os.path.join(tmp_path, "supervised_detector.joblib")
    detector.save(save_file)
    loaded = SupervisedAnomalyDetector.load(save_file)
    assert np.allclose(detector.predict_score(df_X), loaded.predict_score(df_X))


def test_root_cause_classifier(synthetic_features, tmp_path):
    """Test Multiclass Root Cause Classifier."""
    df_X, _, labels = synthetic_features
    clf = RootCauseClassifier(n_estimators=50, random_state=42)
    clf.fit(df_X, labels)

    preds = clf.predict(df_X)
    assert len(preds) == len(df_X)
    assert "Jamming" in preds

    ranked = clf.predict_ranked_causes(df_X, top_k=2)
    assert len(ranked) == len(df_X)
    assert len(ranked[0]) == 2
    assert "cause" in ranked[0][0]
    assert "probability" in ranked[0][0]

    save_file = os.path.join(tmp_path, "rc_clf.joblib")
    clf.save(save_file)
    loaded = RootCauseClassifier.load(save_file)
    assert clf.predict(df_X) == loaded.predict(df_X)


def test_heuristic_severity_estimator():
    """Test heuristic severity computation and tier categorization."""
    estimator = HeuristicSeverityEstimator()

    # Normal sample
    df_normal = pd.DataFrame({
        "DL_BLER": [0.01] * 128,
        "UL_BLER": [0.01] * 128,
        "Estimated_UL_Buffer": [200.0] * 128,
        "UL_SNR": [22.0] * 128,
        "PRB_Utilization_DL": [30.0] * 128,
        "PRB_Utilization_UL": [1.0] * 128,
    })
    res_norm = estimator.compute_severity(df_normal, predicted_anomaly=False)
    assert res_norm["tier"] == "Normal"
    assert res_norm["score"] < 30.0

    # Critical anomaly sample
    df_critical = pd.DataFrame({
        "DL_BLER": [0.50] * 128,
        "UL_BLER": [0.40] * 128,
        "Estimated_UL_Buffer": [50000.0] * 128,
        "UL_SNR": [2.0] * 128,
        "PRB_Utilization_DL": [95.0] * 128,
        "PRB_Utilization_UL": [80.0] * 128,
    })
    res_crit = estimator.compute_severity(df_critical)
    assert res_crit["tier"] == "Critical"
    assert res_crit["score"] >= 65.0
    assert "block_error_impact" in res_crit["components"]
