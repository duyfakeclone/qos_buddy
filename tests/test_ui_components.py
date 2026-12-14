"""Unit tests for UI visualization components and state management."""

import json
import os
import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from app.components.attribution_charts import (
    create_attribution_bar_chart,
    create_root_cause_prob_chart,
    create_top_features_chart,
)
from app.components.kpi_plots import (
    create_cohort_benchmark_chart,
    create_correlation_heatmap,
    create_cross_kpi_scatter,
    create_kpi_timeseries_plot,
    create_rf_overview_plot,
    create_transport_overview_plot,
)
from app.components.metrics_cards import render_health_gauge
from app.state import load_demo_samples, process_sample_data


@pytest.fixture
def mock_df() -> pd.DataFrame:
    """Create a mock 128-step DataFrame with standard KPIs."""
    steps = 128
    return pd.DataFrame({
        "relative_time_sec": np.arange(steps) * 0.1,
        "UL_SNR": np.random.uniform(10, 25, steps),
        "RSRP": np.random.uniform(-110, -70, steps),
        "DL_BLER": np.random.uniform(0.01, 0.15, steps),
        "UL_BLER": np.random.uniform(0.01, 0.10, steps),
        "TX_Bytes": np.random.uniform(1000, 50000, steps),
        "RX_Bytes": np.random.uniform(500, 10000, steps),
        "Estimated_UL_Buffer": np.random.uniform(200, 2000, steps),
        "PRB_Utilization_DL": np.random.uniform(10, 80, steps),
    })


def test_kpi_timeseries_plot(mock_df):
    """Test multi-line KPI timeseries generation."""
    fig = create_kpi_timeseries_plot(mock_df, ["UL_SNR", "RSRP"])
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2


def test_rf_and_transport_plots(mock_df):
    """Test RF and transport subplots generation."""
    rf_fig = create_rf_overview_plot(mock_df)
    assert isinstance(rf_fig, go.Figure)
    assert len(rf_fig.data) == 2

    transport_fig = create_transport_overview_plot(mock_df)
    assert isinstance(transport_fig, go.Figure)
    assert len(transport_fig.data) >= 4


def test_correlation_and_scatter(mock_df):
    """Test correlation heatmap and scatter plots."""
    corr_fig = create_correlation_heatmap(mock_df, ["UL_SNR", "RSRP", "DL_BLER"])
    assert isinstance(corr_fig, go.Figure)

    scatter_fig = create_cross_kpi_scatter(mock_df, "UL_SNR", "DL_BLER")
    assert isinstance(scatter_fig, go.Figure)


def test_cohort_benchmark_chart():
    """Test cohort benchmark chart generation."""
    bench_dict = {
        "cohort_context": {"application": "File", "mobility": "No"},
        "kpi_benchmarks": {
            "UL_SNR": {"sample_mean": 21.0, "cohort_median": 20.0, "cohort_p25": 18.0, "cohort_p75": 22.0},
            "RSRP": {"sample_mean": -85.0, "cohort_median": -80.0, "cohort_p25": -90.0, "cohort_p75": -75.0},
        },
    }
    fig = create_cohort_benchmark_chart(bench_dict)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2


def test_attribution_and_root_cause_charts():
    """Test SHAP attribution and root-cause candidate charts."""
    attr_dict = {
        "method": "TreeSHAP",
        "top_channels": [
            {"channel": "RSRP", "contribution_pct": 50.0},
            {"channel": "DL_BLER", "contribution_pct": 30.0},
        ],
    }
    fig_attr = create_attribution_bar_chart(attr_dict)
    assert isinstance(fig_attr, go.Figure)
    assert len(fig_attr.data) == 1

    top_feats = [
        {"feature": "RSRP_max", "shap_value": 1.25, "abs_importance": 1.25},
        {"feature": "DL_BLER_mean", "shap_value": -0.85, "abs_importance": 0.85},
    ]
    fig_feats = create_top_features_chart(top_feats)
    assert isinstance(fig_feats, go.Figure)

    ranked_causes = [
        {"cause": "Jamming", "probability": 0.95},
        {"cause": "Normal", "probability": 0.05},
    ]
    fig_rc = create_root_cause_prob_chart(ranked_causes)
    assert isinstance(fig_rc, go.Figure)


def test_render_health_gauge():
    """Test semi-circular health gauge indicator."""
    gauge_fig = render_health_gauge(88.5, "Excellent")
    assert isinstance(gauge_fig, go.Figure)


def test_demo_samples_loading():
    """Test loading of pre-cached demo samples."""
    samples = load_demo_samples()
    assert isinstance(samples, list)
    assert len(samples) > 0
    first_entry = samples[0]
    assert "sample" in first_entry
    assert "scenario_name" in first_entry

    df, gt = process_sample_data(first_entry["sample"])
    assert len(df) == 128
    assert "relative_time_sec" in df.columns
    assert isinstance(gt, dict)
