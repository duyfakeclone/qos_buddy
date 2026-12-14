"""Script to train, evaluate, and benchmark baseline ML models on TelecomTS.

Uses a chunk-aware temporal block split, enforces strict test-set isolation,
logs experimental metrics, and saves model artifacts for downstream diagnostics and inference.
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

# Allow running script directly from repository root on all platforms
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
from datasets import load_dataset
from huggingface_hub import list_repo_files

from src.evaluation.evaluation_pipeline import log_experiment, prepare_dataset_splits
from src.evaluation.metrics import (
    evaluate_binary_anomaly_detection,
    evaluate_multiclass_classification,
)
from src.models.anomaly_detector import (
    IsolationForestAnomalyDetector,
    PCAReconstructionAnomalyDetector,
    StatisticalThresholdAnomalyDetector,
    SupervisedAnomalyDetector,
)
from src.models.classifier import RootCauseClassifier
from src.models.severity import HeuristicSeverityEstimator
from src.utils.logging import get_logger

logger = get_logger("baseline_experiments")

ARTIFACTS_DIR = "artifacts/models"
EXPERIMENTS_FILE = "artifacts/experiments.json"


def load_stratified_chunk_dataset(samples_per_chunk: int = 35) -> Dict[str, list]:
    """Load stratified samples from all 33 scenario files, preserving contiguous blocks."""
    files = sorted([f for f in list_repo_files("Govisha/TelecomTS", repo_type="dataset") if f.endswith("chunked.jsonl")])
    logger.info(f"Loading up to {samples_per_chunk} samples from each of {len(files)} chunk files...")

    samples_by_chunk = {}
    for f in files:
        ds = load_dataset("Govisha/TelecomTS", data_files=f, split="train", streaming=True)
        chunk_samples = []
        for s in ds:
            chunk_samples.append(s)
            if len(chunk_samples) >= samples_per_chunk:
                break
        samples_by_chunk[f] = chunk_samples

    total_loaded = sum(len(v) for v in samples_by_chunk.values())
    logger.info(f"Successfully loaded {total_loaded} samples across {len(files)} chunks.")
    return samples_by_chunk


def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    logger.info("=== Training and Benchmarking Baseline Models ===")

    # 1. Load data and create chunk-aware block split
    samples_by_chunk = load_stratified_chunk_dataset(samples_per_chunk=35)
    splits = prepare_dataset_splits(
        samples_by_chunk,
        train_ratio=0.70,
        val_ratio=0.15,
        buffer_windows=3,
    )

    X_train, y_train_bin, y_train_cls = splits["train"]["X"], splits["train"]["y_binary"], splits["train"]["y_class"]
    X_val, y_val_bin, y_val_cls = splits["val"]["X"], splits["val"]["y_binary"], splits["val"]["y_class"]
    X_test, y_test_bin, y_test_cls = splits["test"]["X"], splits["test"]["y_binary"], splits["test"]["y_class"]

    logger.info(f"Train set: {X_train.shape}, Anomaly rate: {np.mean(y_train_bin)*100:.2f}%")
    logger.info(f"Val set:   {X_val.shape}, Anomaly rate: {np.mean(y_val_bin)*100:.2f}%")
    logger.info(f"Test set:  {X_test.shape}, Anomaly rate: {np.mean(y_test_bin)*100:.2f}%")

    # =========================================================================
    # Task 1: Anomaly Detection Baselines
    # =========================================================================
    anomaly_models = {
        "Statistical_3Sigma_Threshold": StatisticalThresholdAnomalyDetector(k_iqr=3.0),
        "Isolation_Forest": IsolationForestAnomalyDetector(n_estimators=150, contamination=0.05, random_state=42),
        "PCA_Reconstruction_Error": PCAReconstructionAnomalyDetector(n_components=0.95, random_state=42),
        "Supervised_LightGBM": SupervisedAnomalyDetector(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=42),
    }

    results_table = []

    for name, model in anomaly_models.items():
        logger.info(f"--- Training {name} ---")
        if isinstance(model, SupervisedAnomalyDetector):
            model.fit(X_train, y_train_bin)
        elif isinstance(model, (StatisticalThresholdAnomalyDetector, PCAReconstructionAnomalyDetector)):
            model.fit(X_train, y_train_bin)  # Fits on normal subset of train
        else:
            model.fit(X_train)

        # Tune threshold on Validation Set (Test set remains untouched!)
        val_scores = model.predict_score(X_val)
        val_eval = evaluate_binary_anomaly_detection(y_val_bin, val_scores)
        best_threshold = val_eval["threshold"]
        model.decision_threshold_ = best_threshold
        logger.info(f"{name}: Optimal Val threshold={best_threshold:.4f}, Val F1={val_eval['f1']:.4f}")

        # Final Evaluation on Held-Out Test Set
        test_scores = model.predict_score(X_test)
        test_eval = evaluate_binary_anomaly_detection(y_test_bin, test_scores, threshold=best_threshold)
        logger.info(
            f"{name} Test Results -> Precision: {test_eval['precision']:.4f}, "
            f"Recall: {test_eval['recall']:.4f}, F1: {test_eval['f1']:.4f}, "
            f"PR-AUC: {test_eval['pr_auc']:.4f}, ROC-AUC: {test_eval['roc_auc']:.4f}"
        )

        # Save model artifact
        save_path = os.path.join(ARTIFACTS_DIR, f"{name.lower()}.joblib")
        model.save(save_path)

        # Log experiment
        log_experiment(
            model_name=name,
            task="anomaly_detection",
            metrics={
                "val": val_eval,
                "test": test_eval,
            },
            parameters={"threshold": best_threshold},
            dataset_info={
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "features": len(X_train.columns),
            },
            filepath=EXPERIMENTS_FILE,
        )

        results_table.append({
            "Model": name,
            "Precision": test_eval["precision"],
            "Recall": test_eval["recall"],
            "F1-Score": test_eval["f1"],
            "PR-AUC": test_eval["pr_auc"],
            "ROC-AUC": test_eval["roc_auc"],
            "Specificity": test_eval["specificity"],
            "Threshold": test_eval["threshold"],
        })

    # =========================================================================
    # Task 2: Root-Cause / Multiclass Classification Baseline
    # =========================================================================
    logger.info("--- Training Multiclass Root-Cause Classifier (Balanced Random Forest) ---")
    rc_classifier = RootCauseClassifier(n_estimators=100, max_depth=12, random_state=42)
    rc_classifier.fit(X_train, y_train_cls)

    val_preds = rc_classifier.predict(X_val)
    val_rc_eval = evaluate_multiclass_classification(y_val_cls, val_preds)

    test_preds = rc_classifier.predict(X_test)
    test_rc_eval = evaluate_multiclass_classification(y_test_cls, test_preds)

    logger.info(
        f"Root-Cause Classifier Test Results -> Macro-F1: {test_rc_eval['macro_f1']:.4f}, "
        f"Weighted-F1: {test_rc_eval['weighted_f1']:.4f}"
    )

    rc_save_path = os.path.join(ARTIFACTS_DIR, "root_cause_classifier.joblib")
    rc_classifier.save(rc_save_path)

    log_experiment(
        model_name="RootCause_RandomForest",
        task="root_cause_classification",
        metrics={
            "val": val_rc_eval,
            "test": test_rc_eval,
        },
        parameters={"n_estimators": 100, "max_depth": 12},
        dataset_info={"train_samples": len(X_train), "classes": rc_classifier.classes_},
        filepath=EXPERIMENTS_FILE,
    )

    # =========================================================================
    # Task 3: Severity Estimator Verification
    # =========================================================================
    logger.info("--- Verifying Heuristic Severity Estimator ---")
    severity_estimator = HeuristicSeverityEstimator()
    sample_normal = splits["test"]["samples"][0]
    sample_anom = next(s for s in splits["test"]["samples"] if s.get("anomalies", {}).get("exists", False))

    norm_sev = severity_estimator.compute_severity(sample_normal)
    anom_sev = severity_estimator.compute_severity(sample_anom)

    logger.info(f"Normal Sample Severity: Score={norm_sev['score']}, Tier={norm_sev['tier']}")
    logger.info(f"Anomalous Sample Severity: Score={anom_sev['score']}, Tier={anom_sev['tier']}")

    # Save summary table
    df_results = pd.DataFrame(results_table)
    summary_path = "artifacts/baseline_comparison.csv"
    df_results.to_csv(summary_path, index=False)
    logger.info(f"\n=== Baseline Anomaly Detection Comparison ===\n{df_results.to_string(index=False)}")
    logger.info("=== Baseline Model Training & Evaluation Complete! ===")


if __name__ == "__main__":
    main()
