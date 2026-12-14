"""Reusable Plotly visualization components for QoS Buddy."""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def create_kpi_timeseries_plot(
    df: pd.DataFrame,
    selected_kpis: List[str],
    title: str = "Multivariate KPI Telemetry Sequences (10 Hz)",
) -> go.Figure:
    """Create an interactive multi-line time-series plot for selected KPIs."""
    fig = go.Figure()

    # Time or sequence step
    if "relative_time_sec" in df.columns:
        x_axis = df["relative_time_sec"]
        x_title = "Relative Time (seconds)"
    else:
        x_axis = np.arange(len(df)) * 0.1
        x_title = "Time Offset (seconds, 10 Hz)"

    for kpi in selected_kpis:
        if kpi in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=df[kpi],
                    mode="lines",
                    name=kpi,
                    hovertemplate=f"<b>{kpi}</b>: %{{y:.2f}}<br>Time: %{{x:.2f}}s<extra></extra>",
                )
            )

    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        xaxis_title=x_title,
        yaxis_title="Value",
        hovermode="x unified",
        template="plotly_white",
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def create_rf_overview_plot(df: pd.DataFrame) -> go.Figure:
    """Create subplots displaying physical RF conditions (SNR and RSRP)."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=("Uplink Signal-to-Noise Ratio (UL_SNR)", "Reference Signal Received Power (RSRP)"),
    )

    x_axis = df["relative_time_sec"] if "relative_time_sec" in df.columns else np.arange(len(df)) * 0.1

    if "UL_SNR" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=df["UL_SNR"],
                mode="lines",
                name="UL_SNR (dB)",
                line=dict(color="#1f77b4", width=2),
                hovertemplate="UL_SNR: %{y:.2f} dB<extra></extra>",
            ),
            row=1,
            col=1,
        )
        # Nominal line at 15 dB
        fig.add_hline(y=15, line_dash="dot", line_color="green", annotation_text="Nominal (15 dB)", row=1, col=1)

    if "RSRP" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=df["RSRP"],
                mode="lines",
                name="RSRP (dBm)",
                line=dict(color="#ff7f0e", width=2),
                hovertemplate="RSRP: %{y:.1f} dBm<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.add_hline(y=-100, line_dash="dot", line_color="orange", annotation_text="Cell Edge (-100 dBm)", row=2, col=1)

    fig.update_layout(
        template="plotly_white",
        height=400,
        margin=dict(l=40, r=40, t=40, b=30),
        hovermode="x unified",
        showlegend=False,
    )
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_yaxes(title_text="dB", row=1, col=1)
    fig.update_yaxes(title_text="dBm", row=2, col=1)
    return fig


def create_transport_overview_plot(df: pd.DataFrame) -> go.Figure:
    """Create subplots displaying transport layer metrics (Throughput and BLER)."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=("Throughput: TX & RX Bytes", "Block Error Rate (DL & UL BLER)"),
    )

    x_axis = df["relative_time_sec"] if "relative_time_sec" in df.columns else np.arange(len(df)) * 0.1

    if "TX_Bytes" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=df["TX_Bytes"],
                mode="lines",
                name="TX Bytes",
                line=dict(color="#2ca02c", width=1.5),
            ),
            row=1,
            col=1,
        )
    if "RX_Bytes" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=df["RX_Bytes"],
                mode="lines",
                name="RX Bytes",
                line=dict(color="#9467bd", width=1.5),
            ),
            row=1,
            col=1,
        )

    if "DL_BLER" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=df["DL_BLER"] * 100.0,
                mode="lines",
                name="DL BLER (%)",
                line=dict(color="#d62728", width=1.8),
            ),
            row=2,
            col=1,
        )
    if "UL_BLER" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=df["UL_BLER"] * 100.0,
                mode="lines",
                name="UL BLER (%)",
                line=dict(color="#e377c2", width=1.8),
            ),
            row=2,
            col=1,
        )
    # Add 10% target baseline
    fig.add_hline(y=10.0, line_dash="dot", line_color="gray", annotation_text="3GPP 10% Target", row=2, col=1)

    fig.update_layout(
        template="plotly_white",
        height=400,
        margin=dict(l=40, r=40, t=40, b=30),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_yaxes(title_text="Bytes / 100ms", row=1, col=1)
    fig.update_yaxes(title_text="BLER %", row=2, col=1)
    return fig


def create_correlation_heatmap(df: pd.DataFrame, kpis: List[str]) -> go.Figure:
    """Create an interactive correlation heatmap across selected KPIs."""
    valid_kpis = [k for k in kpis if k in df.columns]
    if len(valid_kpis) < 2:
        fig = go.Figure()
        fig.update_layout(title="Select at least 2 KPI channels to compute correlation.")
        return fig

    corr = df[valid_kpis].corr().round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        title="Cross-KPI Pearson Correlation Heatmap",
    )
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def create_cross_kpi_scatter(df: pd.DataFrame, x_kpi: str, y_kpi: str) -> go.Figure:
    """Create a 2D scatter plot with fitted linear trendline between two KPIs."""
    if x_kpi not in df.columns or y_kpi not in df.columns:
        fig = go.Figure()
        fig.update_layout(title="Selected KPI not found in sample.")
        return fig

    fig = go.Figure()
    # Scatter points
    fig.add_trace(
        go.Scatter(
            x=df[x_kpi],
            y=df[y_kpi],
            mode="markers",
            marker=dict(size=7, color="#1f77b4", opacity=0.75),
            name="Sample Steps",
            hovertemplate=f"<b>{x_kpi}</b>: %{{x:.2f}}<br><b>{y_kpi}</b>: %{{y:.2f}}<extra></extra>",
        )
    )

    # Compute numpy polyfit trendline without external statsmodels dependency
    try:
        x_clean = df[x_kpi].dropna().values
        y_clean = df[y_kpi].dropna().values
        if len(x_clean) >= 2 and np.std(x_clean) > 1e-6:
            slope, intercept = np.polyfit(x_clean, y_clean, 1)
            x_line = np.linspace(np.min(x_clean), np.max(x_clean), 50)
            y_line = slope * x_line + intercept
            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode="lines",
                    name=f"Linear Fit (Slope: {slope:.3f})",
                    line=dict(color="#d62728", width=2, dash="dash"),
                )
            )
    except Exception:
        pass

    fig.update_layout(
        title=dict(text=f"Cross-KPI Dynamics: {x_kpi} vs. {y_kpi}", font=dict(size=14)),
        xaxis_title=x_kpi,
        yaxis_title=y_kpi,
        template="plotly_white",
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def create_cohort_benchmark_chart(bench_dict: Dict[str, Any]) -> go.Figure:
    """Create a comparison chart showing sample values vs cohort median and IQR."""
    benchmarks = bench_dict.get("kpi_benchmarks", {})
    if not benchmarks:
        return go.Figure()

    kpis = list(benchmarks.keys())
    sample_means = [benchmarks[k]["sample_mean"] for k in kpis]
    cohort_medians = [benchmarks[k]["cohort_median"] for k in kpis]
    p25 = [benchmarks[k]["cohort_p25"] for k in kpis]
    p75 = [benchmarks[k]["cohort_p75"] for k in kpis]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Sample Mean",
            x=kpis,
            y=sample_means,
            marker_color="#1f77b4",
        )
    )

    fig.add_trace(
        go.Bar(
            name="Cohort Median",
            x=kpis,
            y=cohort_medians,
            marker_color="#ff7f0e",
        )
    )

    fig.update_layout(
        barmode="group",
        title=dict(
            text=f"Sample vs Contextual Cohort Benchmarks (Application: {bench_dict.get('cohort_context', {}).get('application')}, Mobility: {bench_dict.get('cohort_context', {}).get('mobility')})",
            font=dict(size=14),
        ),
        yaxis_title="Value",
        template="plotly_white",
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
