"""Unit tests for data validation, schema checking, and feature policy enforcement."""

import pytest
import numpy as np

from src.data.validation import (
    ALL_KPIS,
    NUMERICAL_KPIS,
    PROTOCOL_KPIS,
    ValidationError,
    enforce_feature_policy,
    extract_ground_truth,
    inspect_sample_stats,
    validate_raw_sample,
)


@pytest.fixture
def valid_synthetic_sample():
    """Create a fully compliant synthetic TelecomTS sample."""
    seq_len = 128
    kpis = {}
    for col in NUMERICAL_KPIS:
        kpis[col] = list(np.random.normal(0, 1, size=seq_len).astype(float))
    for col in PROTOCOL_KPIS:
        kpis[col] = ["TCP"] * seq_len

    return {
        "start_time": "2025-01-01 00:00:00.000",
        "end_time": "2025-01-01 00:00:12.700",
        "sampling_rate": 10,
        "KPIs": kpis,
        "description": "Synthetic network traffic with high throughput.",
        "anomalies": {
            "exists": True,
            "type": "Jamming",
            "anomaly_duration": {"start": 20, "end": 60},
            "affected_kpis": ["RSRP", "DL_BLER"],
            "troubleshooting_tickets": "Severe jamming detected on physical layer.",
        },
        "labels": {
            "zone": "A",
            "application": "File",
            "mobility": "No",
            "congestion": "No",
            "anomaly_present": "Yes",
        },
        "QnA": {
            "network": [{"q": "Is network normal?", "a": "No"}],
        },
        "statistics": {
            "RSRP": {"mean": -70.0, "variance": 1.5},
        },
    }


def test_validate_raw_sample_success(valid_synthetic_sample):
    """Test that a well-formed sample passes validation."""
    assert validate_raw_sample(valid_synthetic_sample, expected_seq_len=128) is True


def test_validate_raw_sample_missing_key(valid_synthetic_sample):
    """Test that missing required top-level key raises ValidationError."""
    del valid_synthetic_sample["start_time"]
    with pytest.raises(ValidationError, match="Missing required top-level keys"):
        validate_raw_sample(valid_synthetic_sample)


def test_validate_raw_sample_missing_kpi_channel(valid_synthetic_sample):
    """Test that missing a KPI channel raises ValidationError when strict."""
    del valid_synthetic_sample["KPIs"]["RSRP"]
    with pytest.raises(ValidationError, match="Missing KPI channels"):
        validate_raw_sample(valid_synthetic_sample, strict_channels=True)


def test_validate_raw_sample_mismatched_sequence_length(valid_synthetic_sample):
    """Test that mismatched sequence length raises ValidationError."""
    valid_synthetic_sample["KPIs"]["RSRP"] = valid_synthetic_sample["KPIs"]["RSRP"][:50]
    with pytest.raises(ValidationError, match="Sequence length mismatch"):
        validate_raw_sample(valid_synthetic_sample, expected_seq_len=128)


def test_enforce_feature_policy_strips_leakage(valid_synthetic_sample):
    """Test that enforce_feature_policy strips all ground truth and explanatory fields."""
    sanitized = enforce_feature_policy(valid_synthetic_sample)

    # Must NOT contain leakage fields
    assert "anomalies" not in sanitized
    assert "description" not in sanitized
    assert "QnA" not in sanitized
    assert "troubleshooting_tickets" not in sanitized
    assert "statistics" not in sanitized

    # Allowed inputs
    assert "KPIs" in sanitized
    assert "start_time" in sanitized
    assert "sampling_rate" in sanitized
    assert "context" in sanitized
    assert sanitized["context"]["zone"] == "A"
    assert "anomaly_present" not in sanitized["context"]


def test_extract_ground_truth(valid_synthetic_sample):
    """Test extraction and standardization of ground truth targets."""
    gt = extract_ground_truth(valid_synthetic_sample)

    assert gt["is_anomaly"] is True
    assert gt["anomaly_type"] == "Jamming"
    assert gt["anomaly_start"] == 20
    assert gt["anomaly_end"] == 60
    assert "RSRP" in gt["affected_kpis"]
    assert "Severe jamming detected" in gt["root_cause_ticket"]


def test_inspect_sample_stats(valid_synthetic_sample):
    """Test structural statistics generation."""
    stats = inspect_sample_stats(valid_synthetic_sample)

    assert stats["channel_count"] == len(ALL_KPIS)
    assert stats["sampling_rate"] == 10
    assert "RSRP" in stats["channels"]
    assert stats["channels"]["RSRP"]["length"] == 128
    assert stats["channels"]["RSRP"]["null_count"] == 0
