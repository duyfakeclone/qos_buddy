"""Session state management and caching utilities for QoS Buddy Streamlit dashboard."""

import json
import os
from typing import Any, Dict, List, Optional, Tuple
import joblib
import pandas as pd
import streamlit as st

from src.data.preprocessing import sample_to_dataframe
from src.data.validation import enforce_feature_policy, extract_ground_truth
from src.diagnostics.attribution import KPIAttributor
from src.diagnostics.report import DiagnosticReportGenerator
from src.diagnostics.similar_cases import ContextualBenchmarker, SimilarCaseRetriever
from src.models.anomaly_detector import SupervisedAnomalyDetector
from src.models.classifier import RootCauseClassifier
from src.models.severity import HeuristicSeverityEstimator
from src.scoring.health_score import NetworkHealthScorer
from src.utils.logging import get_logger

logger = get_logger(__name__)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@st.cache_data
def load_demo_samples(file_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load curated demo samples for instant interactive exploration."""
    resolved_path = file_path or os.path.join(PROJECT_ROOT, "data", "demo_samples.json")
    if not os.path.exists(resolved_path):
        return []
    with open(resolved_path, "r") as f:
        return json.load(f)


@st.cache_resource
def load_diagnostic_engine() -> Tuple[
    DiagnosticReportGenerator,
    ContextualBenchmarker,
    SimilarCaseRetriever,
    Dict[str, Any],
]:
    """Load and cache trained models, benchmarker, and case retriever."""
    missing_models: List[str] = []

    # 1. Load Anomaly Detector
    anom_path = os.path.join(PROJECT_ROOT, "artifacts", "models", "supervised_lightgbm.joblib")
    if os.path.exists(anom_path):
        anomaly_detector = joblib.load(anom_path)
    else:
        missing_models.append("artifacts/models/supervised_lightgbm.joblib")
        anomaly_detector = SupervisedAnomalyDetector()

    # 2. Load Root-Cause Classifier
    rc_path = os.path.join(PROJECT_ROOT, "artifacts", "models", "root_cause_classifier.joblib")
    if os.path.exists(rc_path):
        rc_classifier = joblib.load(rc_path)
    else:
        missing_models.append("artifacts/models/root_cause_classifier.joblib")
        rc_classifier = RootCauseClassifier()

    # 3. Initialize Severity and Health Scorer
    severity_estimator = HeuristicSeverityEstimator()
    health_scorer = NetworkHealthScorer()

    # 4. Fit Contextual Benchmarker and Similar Case Retriever on available demo/reference pool
    demo_samples = load_demo_samples()
    reference_raw = [entry["sample"] for entry in demo_samples] if demo_samples else []

    benchmarker = ContextualBenchmarker()
    retriever = SimilarCaseRetriever()

    if reference_raw:
        try:
            benchmarker.fit(reference_raw)
            retriever.fit(reference_raw)
        except Exception as e:
            logger.warning(f"Could not fit retriever/benchmarker on demo pool: {e}")

    # 5. Build Diagnostic Report Generator
    report_generator = DiagnosticReportGenerator(
        anomaly_detector=anomaly_detector,
        root_cause_classifier=rc_classifier,
        severity_estimator=severity_estimator,
        health_scorer=health_scorer,
        benchmarker=benchmarker,
        retriever=retriever,
    )

    models_info = {
        "anomaly_detector": anomaly_detector,
        "root_cause_classifier": rc_classifier,
        "missing_models": missing_models,
        "models_ready": len(missing_models) == 0,
    }

    return report_generator, benchmarker, retriever, models_info


def process_sample_data(sample: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convert raw sample dict to preprocessed DataFrame and ground truth dict."""
    clean_sample = enforce_feature_policy(sample)
    df = sample_to_dataframe(clean_sample, clean_leakage=False, add_time_index=True)
    # Add relative time in seconds (10 Hz = 0.1s per step)
    df["relative_time_sec"] = np_time = [i * 0.1 for i in range(len(df))]
    ground_truth = extract_ground_truth(sample)
    return df, ground_truth
