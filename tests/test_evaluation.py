"""Unit tests for evaluation metrics and pipeline splitting."""

import os
import numpy as np
import pytest

from src.evaluation.evaluation_pipeline import log_experiment, split_chunk_samples
from src.evaluation.metrics import (
    evaluate_binary_anomaly_detection,
    evaluate_multiclass_classification,
)


def test_evaluate_binary_anomaly_detection():
    """Test evaluation of binary anomaly detector metrics."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0])
    y_scores = np.array([0.1, 0.2, 0.15, 0.3, 0.8, 0.9, 0.25, 0.7, 0.05, 0.1])

    metrics = evaluate_binary_anomaly_detection(y_true, y_scores, threshold=0.5)

    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "pr_auc" in metrics
    assert "roc_auc" in metrics
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["confusion_matrix"]["tp"] == 3
    assert metrics["confusion_matrix"]["fp"] == 0


def test_evaluate_multiclass_classification():
    """Test evaluation of multi-class classification metrics."""
    y_true = ["Normal", "Jamming", "Normal", "Antenna_Failure"]
    y_pred = ["Normal", "Jamming", "Jamming", "Antenna_Failure"]

    metrics = evaluate_multiclass_classification(y_true, y_pred)

    assert "macro_f1" in metrics
    assert "weighted_f1" in metrics
    assert "per_class" in metrics
    assert "Jamming" in metrics["per_class"]
    assert metrics["per_class"]["Antenna_Failure"]["f1"] == 1.0


def test_split_chunk_samples_buffer_isolation():
    """Test chunk splitting with safety buffer window to prevent boundary leakage."""
    samples = [{"idx": i} for i in range(100)]
    split = split_chunk_samples(samples, train_ratio=0.70, val_ratio=0.15, buffer_windows=2)

    assert len(split["train"]) == 68  # 0 to 67
    assert split["train"][-1]["idx"] == 67

    # Buffer of 2 drops items 68, 69
    assert split["val"][0]["idx"] == 70
    assert split["val"][-1]["idx"] == 82

    # Buffer of 2 drops items 83, 84
    assert split["test"][0]["idx"] == 85
    assert len(split["test"]) == 15


def test_log_experiment(tmp_path):
    """Test lightweight experiment logging to JSON."""
    log_file = os.path.join(tmp_path, "test_experiments.json")
    record = log_experiment(
        model_name="TestModel",
        task="anomaly_detection",
        metrics={"f1": 0.95},
        parameters={"alpha": 0.1},
        filepath=log_file,
    )

    assert os.path.exists(log_file)
    assert record["model_name"] == "TestModel"
    assert record["metrics"]["f1"] == 0.95
