"""Network Analysis Page for QoS Buddy dashboard."""

import os
import sys

# Ensure repository root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from typing import Any, Dict, List
import pandas as pd
import streamlit as st

from app.components.kpi_plots import (
    create_cohort_benchmark_chart,
    create_correlation_heatmap,
    create_cross_kpi_scatter,
    create_kpi_timeseries_plot,
)

KPI_PRESETS = {
    "Physical Radio (RF)": ["UL_SNR", "RSRP"],
    "Modulation & Coding": ["DL_MCS", "UL_MCS", "DL_BLER", "UL_BLER"],
    "Throughput & Buffer": ["TX_Bytes", "RX_Bytes", "Estimated_UL_Buffer"],
    "Resource Allocation (PRB)": ["PRBs_DL_Current", "PRBs_UL_Current", "PRB_Utilization_DL", "PRB_Utilization_UL", "UL_NPRB"],
    "Packets & Protocols": ["UL_NumberOfPackets", "DL_NumberOfPackets", "protocol_UDP", "protocol_TCP"],
    "All 18 Channels": [
        "UL_SNR", "RSRP", "DL_BLER", "UL_BLER", "DL_MCS", "UL_MCS",
        "TX_Bytes", "RX_Bytes", "Estimated_UL_Buffer", "UL_NPRB",
        "PRBs_DL_Current", "PRBs_UL_Current", "PRB_Utilization_DL",
        "PRB_Utilization_UL", "UL_NumberOfPackets", "DL_NumberOfPackets",
        "protocol_UDP", "protocol_TCP",
    ],
}


def render_network_analysis_page(
    sample: Dict[str, Any],
    df: pd.DataFrame,
    report: Dict[str, Any],
    ground_truth: Dict[str, Any],
):
    """Render Detailed Network Analysis page."""
    st.markdown("## 🔍 In-Depth Network Telemetry Analysis")
    st.markdown(
        "Interactive exploration of multivariate KPI channels, temporal dynamics, "
        "cross-metric dependencies, and contextual cohort benchmarking."
    )

    available_kpis = [c for c in df.select_dtypes(include=["number"]).columns if c not in ["relative_time_sec", "timestamp"]]

    # 1. Interactive KPI Telemetry Visualizer
    st.markdown("### 📈 Interactive Channel Visualizer")
    c1, c2 = st.columns([1, 2])
    with c1:
        preset_choice = st.selectbox("Quick Channel Preset:", list(KPI_PRESETS.keys()), index=0)
    with c2:
        default_selection = [k for k in KPI_PRESETS[preset_choice] if k in available_kpis]
        selected_kpis = st.multiselect("Active Channels:", available_kpis, default=default_selection)

    if selected_kpis:
        st.plotly_chart(
            create_kpi_timeseries_plot(df, selected_kpis, title=f"Telemetry Sequences: {', '.join(selected_kpis)}"),
            use_container_width=True,
        )
    else:
        st.warning("Please select at least one KPI channel to display.")

    st.divider()

    # 2. Statistical Analysis & Distribution Quantiles
    st.markdown("### 📊 Distribution Statistics & Quantiles")
    if selected_kpis:
        stats_data = []
        for col in selected_kpis:
            s = df[col]
            q25 = float(s.quantile(0.25))
            q75 = float(s.quantile(0.75))
            stats_data.append({
                "Channel": col,
                "Mean": round(float(s.mean()), 3),
                "Median (P50)": round(float(s.median()), 3),
                "Std Dev": round(float(s.std()), 3),
                "P10": round(float(s.quantile(0.10)), 3),
                "P25": round(q25, 3),
                "P75": round(q75, 3),
                "P90": round(float(s.quantile(0.90)), 3),
                "IQR": round(q75 - q25, 3),
                "Min": round(float(s.min()), 3),
                "Max": round(float(s.max()), 3),
            })
        st.dataframe(pd.DataFrame(stats_data), use_container_width=True, hide_index=True)

    st.divider()

    # 3. Cross-KPI Relationships & Correlation Analysis
    st.markdown("### 🔗 Cross-KPI Dependencies & Correlation")
    tab_corr, tab_scatter = st.tabs(["🗂️ Correlation Matrix Heatmap", "🎯 Cross-Channel Scatter & OLS Trend"])

    with tab_corr:
        corr_kpis = st.multiselect(
            "Select channels for correlation analysis:",
            available_kpis,
            default=["UL_SNR", "RSRP", "DL_BLER", "TX_Bytes", "RX_Bytes", "Estimated_UL_Buffer", "PRB_Utilization_DL"],
        )
        if len(corr_kpis) >= 2:
            st.plotly_chart(create_correlation_heatmap(df, corr_kpis), use_container_width=True)
        else:
            st.info("Select at least 2 KPI channels to compute the correlation matrix.")

    with tab_scatter:
        sc1, sc2 = st.columns(2)
        with sc1:
            x_kpi = st.selectbox("X-Axis Channel:", available_kpis, index=available_kpis.index("UL_SNR") if "UL_SNR" in available_kpis else 0)
        with sc2:
            y_kpi = st.selectbox("Y-Axis Channel:", available_kpis, index=available_kpis.index("DL_BLER") if "DL_BLER" in available_kpis else 1)

        st.plotly_chart(create_cross_kpi_scatter(df, x_kpi, y_kpi), use_container_width=True)

    st.divider()

    # 4. Context-Aware Benchmarking
    st.markdown("### 🌐 Contextual Cohort Benchmarking")
    st.markdown(
        "Compares sample behavior against historical operating cohorts sharing the same "
        "application and mobility state. This prevents unfair comparisons (e.g., comparing video streaming against file transfers)."
    )

    bench = report.get("contextual_benchmark", {})
    if bench and "kpi_benchmarks" in bench:
        st.plotly_chart(create_cohort_benchmark_chart(bench), use_container_width=True)

        bench_table = []
        for kpi, b_info in bench["kpi_benchmarks"].items():
            bench_table.append({
                "KPI Channel": kpi,
                "Sample Mean": b_info["sample_mean"],
                "Cohort Median": b_info["cohort_median"],
                "Cohort IQR [P25 - P75]": f"[{b_info['cohort_p25']}, {b_info['cohort_p75']}]",
                "Robust Z-Score": b_info["robust_z_score"],
                "Cohort Percentile": f"{b_info['cohort_percentile']}%",
            })
        st.dataframe(pd.DataFrame(bench_table), use_container_width=True, hide_index=True)
        st.caption(f"**Methodology:** {bench.get('methodology', '')}")
    else:
        st.info("Contextual benchmark data is not currently available for this sample.")
