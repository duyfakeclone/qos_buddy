"""Unit tests for the feature extraction module."""

import numpy as np
import pandas as pd
import pytest

from src.features.extractor import (
    extract_features_from_dataset,
    extract_features_from_sample,
    extract_single_channel_features,
)


def test_extract_single_channel_features():
    """Test feature extraction from a single 1D time-series array."""
    data = np.sin(np.linspace(0, 10, 128))
    feats = extract_single_channel_features(data, "RSRP")

    assert "RSRP_mean" in feats
    assert "RSRP_median" in feats
    assert "RSRP_std" in feats
    assert "RSRP_iqr" in feats
    assert "RSRP_lag1_autocorr" in feats
    assert "RSRP_trend_slope" in feats
    assert "RSRP_mad" in feats
    assert isinstance(feats["RSRP_mean"], float)


def test_extract_features_from_sample():
    """Test extracting features from a raw sample dictionary."""
    seq_len = 128
    sample = {
        "start_time": "2025-01-01 00:00:00.000",
        "end_time": "2025-01-01 00:00:12.700",
        "sampling_rate": 10,
        "KPIs": {
            "RSRP": list(np.random.normal(-100, 5, seq_len)),
            "DL_BLER": list(np.random.uniform(0, 0.05, seq_len)),
            "TX_Bytes": list(np.random.uniform(1000, 50000, seq_len)),
            "RX_Bytes": list(np.random.uniform(500, 2000, seq_len)),
        },
        "description": "High throughput test session with file transfer.",
        "anomalies": {"exists": False},
    }

    feats = extract_features_from_sample(sample, channels=["RSRP", "DL_BLER", "TX_Bytes", "RX_Bytes"])

    # Ensure descriptive/leakage fields are not in features
    for key in feats:
        assert "description" not in key
        assert "anomalies" not in key

    assert "RSRP_mean" in feats
    assert "TX_Bytes_burstiness" in feats
    assert "cross_traffic_ratio" in feats


def test_extract_features_from_dataset():
    """Test batch extraction returning a structured pandas DataFrame."""
    seq_len = 128
    samples = [
        {
            "start_time": f"2025-01-01 00:0{i}:00.000",
            "end_time": f"2025-01-01 00:0{i}:12.700",
            "sampling_rate": 10,
            "KPIs": {
                "RSRP": list(np.random.normal(-105, 5, seq_len)),
                "DL_BLER": list(np.random.uniform(0, 0.1, seq_len)),
            },
        }
        for i in range(3)
    ]

    df_feats = extract_features_from_dataset(samples, channels=["RSRP", "DL_BLER"])
    assert isinstance(df_feats, pd.DataFrame)
    assert len(df_feats) == 3
    assert "RSRP_mean" in df_feats.columns
    assert "DL_BLER_std" in df_feats.columns
