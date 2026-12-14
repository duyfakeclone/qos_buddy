"""Overview Page for QoS Buddy dashboard."""

import os
import sys

# Ensure repository root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from typing import Any, Dict
import pandas as pd
import streamlit as st

from app.components.kpi_plots import (
    create_rf_overview_plot,
    create_transport_overview_plot,
)
from app.components.metrics_cards import (
    render_anomaly_card,
    render_health_gauge,
    render_severity_pill,
)


def render_overview_page(
    sample: Dict[str, Any],
    df: pd.DataFrame,
    report: Dict[str, Any],
    ground_truth: Dict[str, Any],
):
    """Render Executive Overview page."""
    st.markdown("## 📡 Executive Network Health & Status Overview")
    st.markdown(
        "Real-time synthesis of cellular radio link quality, transport reliability, "
        "and machine learning anomaly diagnostics."
    )

    overview = report.get("overview", {})
    health_score = overview.get("health_score", 100.0)
    health_rating = overview.get("health_rating", "Excellent")
    is_anomaly = overview.get("is_anomaly", False)
    confidence = overview.get("anomaly_confidence", 0.0)
    severity_tier = overview.get("severity_tier", "Nominal")
    severity_score = overview.get("severity_score", 0.0)

    # 1. Top KPI Metric Cards (3 Columns)
    col1, col2, col3 = st.columns([1.2, 1.3, 1.5])

    with col1:
        st.plotly_chart(
            render_health_gauge(health_score, health_rating),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    with col2:
        st.markdown("#### Diagnostic Status")
        render_anomaly_card(is_anomaly, confidence)
        st.markdown("**Assessed Severity Tier:**")
        render_severity_pill(severity_tier, severity_score)

    with col3:
        st.markdown("#### Context & Session Metadata")
        ctx = ground_truth.get("contextual_labels", {})
        meta_df = pd.DataFrame([
            {"Parameter": "Application", "Value": ctx.get("application", "Unknown")},
            {"Parameter": "Mobility Mode", "Value": ctx.get("mobility", "Unknown")},
            {"Parameter": "Congestion State", "Value": ctx.get("congestion", "Unknown")},
            {"Parameter": "Coverage Zone", "Value": ctx.get("zone", "Unknown")},
            {"Parameter": "Start Time", "Value": str(sample.get("start_time", "N/A"))},
            {"Parameter": "Duration", "Value": "128 steps (12.8s @ 10Hz)"},
        ])
        st.dataframe(meta_df, use_container_width=True, hide_index=True)

    st.divider()

    # 2. Executive Diagnostic Narrative Callout
    st.markdown("### 📝 Operations Diagnostic Brief")
    narrative = report.get("narrative_summary", "No narrative available.")
    st.info(f"**Automated Telemetry Assessment:**\n\n{narrative}")

    st.divider()

    # 3. Interactive Primary Telemetry Time-Series
    st.markdown("### 📊 Primary Telemetry Sequences (10 Hz)")
    tab_rf, tab_transport, tab_summary = st.tabs([
        "📶 Physical Radio Layer (RF)",
        "🚀 Transport & Reliability (Throughput / BLER)",
        "📋 18-Channel KPI Summary Table",
    ])

    with tab_rf:
        st.plotly_chart(create_rf_overview_plot(df), use_container_width=True)

    with tab_transport:
        st.plotly_chart(create_transport_overview_plot(df), use_container_width=True)

    with tab_summary:
        st.markdown("#### Sample Telemetry Channel Statistics (128 steps)")
        kpi_cols = [c for c in df.select_dtypes(include=["number"]).columns if c not in ["relative_time_sec", "timestamp"]]
        summary_stats = []
        for col in kpi_cols:
            summary_stats.append({
                "KPI Channel": col,
                "Mean": round(float(df[col].mean()), 2),
                "Median": round(float(df[col].median()), 2),
                "Std Dev": round(float(df[col].std()), 2),
                "Min": round(float(df[col].min()), 2),
                "Max": round(float(df[col].max()), 2),
            })
        st.dataframe(pd.DataFrame(summary_stats), use_container_width=True, hide_index=True)
