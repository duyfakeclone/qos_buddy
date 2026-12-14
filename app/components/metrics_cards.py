"""Metric cards and indicators for QoS Buddy dashboard."""

from typing import Any, Dict, Optional
import streamlit as st
import plotly.graph_objects as go


def render_health_gauge(score: float, rating: str) -> go.Figure:
    """Render a semi-circular dial gauge for the composite Network Health Score."""
    # Color logic
    if score >= 85.0:
        bar_color = "#2ca02c"
    elif score >= 70.0:
        bar_color = "#1f77b4"
    elif score >= 50.0:
        bar_color = "#ff7f0e"
    else:
        bar_color = "#d62728"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 32, "color": "#2c3e50"}},
            title={"text": f"<b>Network Health: {rating}</b>", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "darkblue"},
                "bar": {"color": bar_color, "thickness": 0.3},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "gray",
                "steps": [
                    {"range": [0, 50], "color": "#fde8e8"},
                    {"range": [50, 70], "color": "#fef0db"},
                    {"range": [70, 85], "color": "#e8f4fd"},
                    {"range": [85, 100], "color": "#e8f8ec"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        height=220,
        margin=dict(l=25, r=25, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_anomaly_card(is_anomaly: bool, confidence: float):
    """Render an executive status card for anomaly detection."""
    if is_anomaly:
        st.error(
            f"⚠️ **ANOMALY DETECTED** ({confidence:.1f}% confidence)\n\n"
            f"Telemetry exceeds learned baseline behavior. Actionable diagnostics required."
        )
    else:
        st.success(
            f"✅ **NOMINAL STATE** (Normal confidence: {100.0 - confidence:.1f}%)\n\n"
            f"All tracked radio and transport channels are operating within expected thresholds."
        )


def render_severity_pill(tier: str, score: float):
    """Render severity tier badge."""
    colors = {
        "Nominal": "background-color: #e8f8ec; color: #1e7e34;",
        "Mild": "background-color: #e8f4fd; color: #115598;",
        "Moderate": "background-color: #fef0db; color: #b76e00;",
        "Severe": "background-color: #fde8e8; color: #bd2130;",
        "Critical": "background-color: #721c24; color: #ffffff;",
    }
    style = colors.get(tier, "background-color: #f0f0f0; color: #333333;")
    st.markdown(
        f"""
        <div style="padding: 8px 14px; border-radius: 6px; font-weight: bold; display: inline-block; {style}">
            Severity: {tier} ({score:.1f}/100)
        </div>
        """,
        unsafe_allow_html=True,
    )
