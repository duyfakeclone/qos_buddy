"""Unit tests for attribution, benchmarking, case retrieval, and diagnostic reporting."""

import numpy as np
import pandas as pd
import pytest

from src.data.validation import NUMERICAL_KPIS
from src.diagnostics.attribution import KPIAttributor
from src.diagnostics.report import DiagnosticReportGenerator
from src.diagnostics.similar_cases import ContextualBenchmarker, SimilarCaseRetriever
from src.models.anomaly_detector import StatisticalThresholdAnomalyDetector, SupervisedAnomalyDetector
from src.models.classifier import RootCauseClassifier


@pytest.fixture
def sample_diagnostic_data():
    """Create a suite of synthetic samples and pre-fitted models for diagnostics testing."""
    seq_len = 128
    np.random.seed(42)

    samples = []
    for i in range(15):
        kpis = {ch: list(np.random.normal(0, 1, seq_len)) for ch in NUMERICAL_KPIS}
        is_anom = (i >= 10)
        if is_anom:
            kpis["Estimated_UL_Buffer"] = list(np.random.uniform(5000, 20000, seq_len))
            kpis["DL_BLER"] = list(np.random.uniform(0.3, 0.8, seq_len))

        samples.append({
            "start_time": f"2025-01-01 00:0{i}:00.000",
            "end_time": f"2025-01-01 00:0{i}:12.700",
            "sampling_rate": 10,
            "KPIs": kpis,
            "file": f"file_{i//5}.jsonl",
            "labels": {
                "application": "File" if i % 2 == 0 else "Twitch",
                "mobility": "No",
                "zone": "A",
                "anomaly_present": "Yes" if is_anom else "No",
            },
            "anomalies": {
                "exists": is_anom,
                "type": "Buffer Overflow" if is_anom else "",
                "affected_kpis": ["Estimated_UL_Buffer"] if is_anom else [],
            },
        })

    return samples


def test_kpi_attributor_treeshap(sample_diagnostic_data):
    """Test exact TreeSHAP attribution with Supervised LightGBM."""
    from src.features.extractor import extract_features_from_dataset
    df_X = extract_features_from_dataset(sample_diagnostic_data)
    y = np.array([0] * 10 + [1] * 5)

    model = SupervisedAnomalyDetector(n_estimators=30, random_state=42)
    model.fit(df_X, y)

    attributor = KPIAttributor(model)
    query_sample = sample_diagnostic_data[-1]  # Anomalous sample
    result = attributor.attribute_sample(query_sample, top_k=3)

    assert result["method"] == "TreeSHAP"
    assert len(result["top_channels"]) == 3
    assert "channel" in result["top_channels"][0]
    assert "contribution_pct" in result["top_channels"][0]
    assert "disclaimer" in result


def test_kpi_attributor_perturbation(sample_diagnostic_data):
    """Test model-agnostic perturbation attribution with Statistical Detector."""
    from src.features.extractor import extract_features_from_dataset
    df_X = extract_features_from_dataset(sample_diagnostic_data)
    y = np.array([0] * 10 + [1] * 5)

    model = StatisticalThresholdAnomalyDetector()
    model.fit(df_X, y)

    attributor = KPIAttributor(model)
    query_sample = sample_diagnostic_data[-1]
    result = attributor.attribute_sample(query_sample, top_k=3)

    assert result["method"] == "PerturbationSensitivity"
    assert len(result["top_channels"]) == 3


def test_contextual_benchmarker(sample_diagnostic_data):
    """Test contextual benchmarking against matching application cohort."""
    benchmarker = ContextualBenchmarker()
    benchmarker.fit(sample_diagnostic_data)

    query_sample = sample_diagnostic_data[0]
    result = benchmarker.benchmark_sample(query_sample, key_kpis=["RSRP", "Estimated_UL_Buffer"])

    assert "cohort_context" in result
    assert "kpi_benchmarks" in result
    assert "Estimated_UL_Buffer" in result["kpi_benchmarks"]
    assert "robust_z_score" in result["kpi_benchmarks"]["Estimated_UL_Buffer"]


def test_similar_case_retriever(sample_diagnostic_data):
    """Test retrieving nearest neighbor cases while excluding same file/time."""
    retriever = SimilarCaseRetriever()
    retriever.fit(sample_diagnostic_data)

    query_sample = sample_diagnostic_data[0]
    neighbors = retriever.retrieve(query_sample, top_k=3, exclude_same_file=True)

    assert len(neighbors) == 3
    assert "similarity_score" in neighbors[0]
    # Check that query sample was not returned
    for n in neighbors:
        assert n["start_time"] != query_sample["start_time"]


def test_diagnostic_report_generator(sample_diagnostic_data):
    """Test full diagnostic report generation end-to-end."""
    from src.features.extractor import extract_features_from_dataset
    df_X = extract_features_from_dataset(sample_diagnostic_data)
    y_bin = np.array([0] * 10 + [1] * 5)
    y_cls = ["Normal"] * 10 + ["Buffer Overflow"] * 5

    detector = SupervisedAnomalyDetector(n_estimators=30, random_state=42)
    detector.fit(df_X, y_bin)

    classifier = RootCauseClassifier(n_estimators=30, random_state=42)
    classifier.fit(df_X, y_cls)

    benchmarker = ContextualBenchmarker().fit(sample_diagnostic_data)
    retriever = SimilarCaseRetriever().fit(sample_diagnostic_data)

    generator = DiagnosticReportGenerator(
        anomaly_detector=detector,
        root_cause_classifier=classifier,
        benchmarker=benchmarker,
        retriever=retriever,
    )

    anom_sample = sample_diagnostic_data[-1]
    report = generator.generate_report(anom_sample)

    assert "overview" in report
    assert report["overview"]["is_anomaly"] is True
    assert "root_cause_analysis" in report
    assert len(report["root_cause_analysis"]["ranked_causes"]) > 0
    assert "kpi_attribution" in report
    assert "severity_breakdown" in report
    assert "health_breakdown" in report
    assert "narrative_summary" in report
    assert "disclaimer" in report
    assert "Correlations and feature attributions do NOT guarantee" in report["disclaimer"]
