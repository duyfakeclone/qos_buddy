"""Unit tests for the Network Health Scorer module."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.health_score import NetworkHealthScorer


def test_health_scorer_nominal_conditions():
    """Test that a healthy sample scores high."""
    scorer = NetworkHealthScorer()
    df_clean = pd.DataFrame({
        "UL_SNR": [24.0] * 128,
        "RSRP": [-85.0] * 128,
        "DL_BLER": [0.001] * 128,
        "UL_BLER": [0.001] * 128,
        "Estimated_UL_Buffer": [250.0] * 128,
    })

    result = scorer.score_sample(df_clean, anomaly_probability=0.02)

    assert result["health_score"] >= 85.0
    assert result["rating"] == "Excellent"
    assert "components" in result
    assert result["components"]["transmission_reliability"] >= 95.0


def test_health_scorer_severe_outage():
    """Test that severe network degradation yields low health score."""
    scorer = NetworkHealthScorer()
    df_broken = pd.DataFrame({
        "UL_SNR": [2.0] * 128,
        "RSRP": [-128.0] * 128,
        "DL_BLER": [0.60] * 128,
        "UL_BLER": [0.60] * 128,
        "Estimated_UL_Buffer": [80000.0] * 128,
    })

    result = scorer.score_sample(df_broken, anomaly_probability=0.98)

    assert result["health_score"] < 40.0
    assert result["rating"] == "Critical"
    assert result["components"]["transmission_reliability"] == 0.0
