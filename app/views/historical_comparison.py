"""Historical Comparison Page for QoS Buddy dashboard."""

import os
import sys

# Ensure repository root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from typing import Any, Dict, List
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.state import process_sample_data


def render_historical_comparison_page(
    sample: Dict[str, Any],
    df: pd.DataFrame,
    report: Dict[str, Any],
    ground_truth: Dict[str, Any],
    retriever_pool: List[Dict[str, Any]],
):
    """Render Historical Case Retrieval & Comparison page."""
    st.markdown("## 📚 Similar Historical Incident Retrieval")
    st.markdown(
        "Retrieves nearest past telemetry windows from the reference incident database using "
        "cosine similarity over robustly normalized feature representations. Prevents trivial self-matches "
        "and temporal session leakage."
    )

    similar_cases = report.get("similar_historical_cases", [])

    if not similar_cases:
        st.info("No similar historical cases found in the current indexed reference pool.")
        return

    # 1. Similarity Summary Table
    st.markdown("### 1. Retrieved Historical Incidents")

    cases_table = []
    for rank, case in enumerate(similar_cases, start=1):
        ctx = case.get("context", {})
        cases_table.append({
            "Rank": f"#{rank}",
            "Cosine Similarity": f"{case['similarity_score']:.3f}",
            "Anomaly State": "⚠️ Anomaly" if case["is_anomaly"] else "✅ Normal",
            "Historical Incident Type": case.get("anomaly_type", "Normal"),
            "Application": ctx.get("application", "Unknown"),
            "Mobility": ctx.get("mobility", "Unknown"),
            "Affected KPIs": ", ".join(case.get("affected_kpis", [])) or "None",
            "Historical Timestamp": case.get("start_time", "N/A"),
        })

    st.dataframe(pd.DataFrame(cases_table), use_container_width=True, hide_index=True)

    st.divider()

    # 2. Visual Comparative Overlay
    st.markdown("### 2. Telemetry Pattern Overlay: Current Sample vs. Historical Match")

    # Select which candidate to compare against
    candidate_options = [f"#{i+1} ({c['anomaly_type']}, Sim: {c['similarity_score']:.3f})" for i, c in enumerate(similar_cases)]
    selected_cand_idx = st.selectbox("Select Historical Incident to Compare:", range(len(candidate_options)), format_func=lambda i: candidate_options[i])

    matched_case = similar_cases[selected_cand_idx]
    ref_idx = matched_case.get("sample_index")

    # Find the matched raw sample from retriever_pool
    if ref_idx is not None and ref_idx < len(retriever_pool):
        hist_raw = retriever_pool[ref_idx]
        hist_df, hist_gt = process_sample_data(hist_raw)

        # Allow user to pick KPI to overlay
        common_kpis = [c for c in df.columns if c in hist_df.columns and c not in ["relative_time_sec", "timestamp"]]
        default_kpi = "UL_SNR" if "UL_SNR" in common_kpis else common_kpis[0]
        compare_kpi = st.selectbox("Select KPI to Overlay:", common_kpis, index=common_kpis.index(default_kpi))

        x_curr = df["relative_time_sec"] if "relative_time_sec" in df.columns else np.arange(len(df)) * 0.1
        x_hist = hist_df["relative_time_sec"] if "relative_time_sec" in hist_df.columns else np.arange(len(hist_df)) * 0.1

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=x_curr,
                y=df[compare_kpi],
                mode="lines",
                name=f"Current Sample ({ground_truth.get('anomaly_type') or 'Current'})",
                line=dict(color="#1f77b4", width=2.5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_hist,
                y=hist_df[compare_kpi],
                mode="lines",
                name=f"Historical Match #{selected_cand_idx+1} ({matched_case.get('anomaly_type')})",
                line=dict(color="#d62728", width=2, dash="dash"),
            )
        )
        fig.update_layout(
            title=dict(text=f"Trajectory Comparison for {compare_kpi}", font=dict(size=14)),
            xaxis_title="Time Offset (seconds, 10 Hz)",
            yaxis_title=f"{compare_kpi} Value",
            template="plotly_white",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=40, r=40, t=50, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Full sequence telemetry for the selected historical reference is not cached in local memory.")
