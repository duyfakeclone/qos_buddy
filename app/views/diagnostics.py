"""Diagnostics & Explainability Page for QoS Buddy dashboard."""

import os
import sys

# Ensure repository root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from typing import Any, Dict
import pandas as pd
import streamlit as st

from app.components.attribution_charts import (
    create_attribution_bar_chart,
    create_root_cause_prob_chart,
    create_top_features_chart,
)


def render_diagnostics_page(
    sample: Dict[str, Any],
    df: pd.DataFrame,
    report: Dict[str, Any],
    ground_truth: Dict[str, Any],
):
    """Render Diagnostics & Explainability page."""
    st.markdown("## 🧠 Machine Learning Diagnostics & Explainability")
    st.markdown(
        "Interpretable model predictions, probabilistic root-cause candidate rankings, "
        "and exact TreeSHAP feature attribution."
    )

    overview = report.get("overview", {})
    is_anomaly = overview.get("is_anomaly", False)
    confidence = overview.get("anomaly_confidence", 0.0)

    # 1. Anomaly Classification Summary
    st.markdown("### 1. Anomaly Detection Classification")
    d_col1, d_col2 = st.columns([1, 2])

    with d_col1:
        st.metric(
            label="Supervised Anomaly Probability",
            value=f"{confidence:.1f}%",
            delta="Anomaly Triggered" if is_anomaly else "Normal Range",
            delta_color="inverse" if is_anomaly else "normal",
        )
        st.caption("Operating Threshold: **50.0%** calibrated probability.")

    with d_col2:
        if is_anomaly:
            st.error(
                f"**ALERT: Anomalous Behavior Detected**\n\n"
                f"The sample exhibits multivariate deviations that depart significantly from learned nominal "
                f"operating distributions. See root-cause rankings and channel attributions below."
            )
        else:
            st.success(
                f"**STATUS: Nominal Operating Conditions**\n\n"
                f"Model evaluation confirms that telemetry parameters align with normal cellular performance patterns."
            )

    st.divider()

    # 2. Probabilistic Root-Cause Candidates Ranking
    st.markdown("### 2. Probabilistic Root-Cause Analysis")
    st.markdown(
        "Candidate fault modes evaluated by a balanced multi-class classifier trained on TelecomTS anomaly scenarios."
    )

    rc_data = report.get("root_cause_analysis", {})
    ranked_causes = rc_data.get("ranked_causes", [])

    if ranked_causes:
        c1, c2 = st.columns([1.5, 1])
        with c1:
            st.plotly_chart(create_root_cause_prob_chart(ranked_causes), use_container_width=True)
        with c2:
            st.markdown("#### Candidate Fault Ranking")
            rc_table = []
            for rank, c_info in enumerate(ranked_causes, start=1):
                rc_table.append({
                    "Rank": f"#{rank}",
                    "Candidate Root Cause": c_info["cause"],
                    "Assigned Probability": f"{c_info['probability']*100:.1f}%",
                })
            st.dataframe(pd.DataFrame(rc_table), use_container_width=True, hide_index=True)
            st.caption(f"**Basis:** {rc_data.get('confidence_statement', '')}")
    else:
        st.info("No root-cause classifier predictions available.")

    st.divider()

    # 3. KPI Channel & Feature Attribution (TreeSHAP)
    st.markdown("### 3. Model Explainability & Feature Attribution")
    st.markdown(
        "Identifies which physical channels and statistical features exerted the greatest mathematical "
        "influence on the model's anomaly score."
    )

    attr = report.get("kpi_attribution", {})
    if attr:
        a_col1, a_col2 = st.columns(2)
        with a_col1:
            st.plotly_chart(create_attribution_bar_chart(attr), use_container_width=True)
        with a_col2:
            top_features = attr.get("top_features", [])
            st.plotly_chart(create_top_features_chart(top_features), use_container_width=True)

        with st.expander("🔬 View Detailed Top Statistical Features Table (SHAP)"):
            if top_features:
                f_df = pd.DataFrame(top_features)
                f_df["Direction"] = f_df["shap_value"].apply(lambda v: "Toward Anomaly" if v > 0 else "Toward Normal")
                f_df["SHAP Value"] = f_df["shap_value"].round(4)
                f_df["Abs Impact"] = f_df["abs_importance"].round(4)
                st.dataframe(
                    f_df[["feature", "Direction", "SHAP Value", "Abs Impact"]],
                    use_container_width=True,
                    hide_index=True,
                )

    st.divider()

    # 4. Severity & Health Scoring Decomposition
    st.markdown("### 4. Health & Severity Component Breakdown")
    s_col1, s_col2 = st.columns(2)

    with s_col1:
        st.markdown("#### 3GPP-Aligned Health Score Decomposition")
        health = report.get("health_breakdown", {})
        h_comps = health.get("components", {})
        if h_comps:
            h_df = pd.DataFrame([
                {"Component": "Physical Layer Quality (SNR / RSRP)", "Score": f"{h_comps.get('physical_layer_quality', 0):.1f} / 100", "Weight": "25%"},
                {"Component": "Transmission Reliability (BLER)", "Score": f"{h_comps.get('transmission_reliability', 0):.1f} / 100", "Weight": "35%"},
                {"Component": "Buffer & Stability (Buffer Congestion)", "Score": f"{h_comps.get('buffer_stability', 0):.1f} / 100", "Weight": "20%"},
                {"Component": "Anomaly Risk Integrity (Model Anomaly)", "Score": f"{h_comps.get('anomaly_integrity', 0):.1f} / 100", "Weight": "20%"},
            ])
            st.dataframe(h_df, use_container_width=True, hide_index=True)
            st.caption(f"**Methodology:** {health.get('methodology', '')}")

    with s_col2:
        st.markdown("#### Analytical Severity Breakdown")
        sev = report.get("severity_breakdown", {})
        s_comps = sev.get("components", {})
        if s_comps:
            sev_df = pd.DataFrame([
                {"Factor": "Block Error Rate (BLER) Penalty", "Points": f"{s_comps.get('block_error_impact', 0):.1f}"},
                {"Factor": "Buffer Overflow Congestion", "Points": f"{s_comps.get('buffer_congestion_impact', 0):.1f}"},
                {"Factor": "RF Signal Degradation", "Points": f"{s_comps.get('signal_quality_impact', 0):.1f}"},
                {"Factor": "Resource PRB Saturation", "Points": f"{s_comps.get('resource_saturation_impact', 0):.1f}"},
            ])
            st.dataframe(sev_df, use_container_width=True, hide_index=True)
            st.caption(f"**Methodology:** {sev.get('methodology', '')}")

    st.divider()

    # 5. Scientific Integrity Disclaimer
    st.markdown("### ⚖️ Research Integrity & Causality Disclaimer")
    disclaimer = report.get(
        "disclaimer",
        "Diagnoses represent model inference and statistical associations. "
        "Correlations and feature attributions do NOT guarantee verified causal root causes."
    )
    st.warning(f"⚠️ **Notice for Network Operations & Engineering:**\n\n{disclaimer}")
