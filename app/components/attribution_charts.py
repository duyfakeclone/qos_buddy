"""Explainability and attribution chart components for QoS Buddy."""

from typing import Any, Dict, List
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def create_attribution_bar_chart(attr_result: Dict[str, Any]) -> go.Figure:
    """Create a horizontal bar chart of channel contributions."""
    top_channels = attr_result.get("top_channels", [])
    if not top_channels:
        return go.Figure()

    df = pd.DataFrame(top_channels)
    # Sort ascending for clean bottom-to-top horizontal bar chart
    df = df.sort_values("contribution_pct", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=df["contribution_pct"],
            y=df["channel"],
            orientation="h",
            marker=dict(
                color=df["contribution_pct"],
                colorscale="Blues",
                showscale=False,
            ),
            text=df["contribution_pct"].apply(lambda v: f"{v:.1f}%"),
            textposition="auto",
            hovertemplate="<b>%{y}</b>: %{x:.2f}% contribution<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"KPI Channel Importance ({attr_result.get('method', 'Attribution')})",
            font=dict(size=14),
        ),
        xaxis_title="Relative Contribution (%)",
        yaxis_title="Channel",
        template="plotly_white",
        height=320,
        margin=dict(l=40, r=40, t=40, b=40),
    )
    return fig


def create_top_features_chart(top_features: List[Dict[str, Any]]) -> go.Figure:
    """Create a signed impact waterfall / bar chart for individual statistical features."""
    if not top_features:
        return go.Figure()

    df = pd.DataFrame(top_features[:10])
    df = df.sort_values("shap_value", ascending=True)

    colors = ["#d62728" if v > 0 else "#2ca02c" for v in df["shap_value"]]

    fig = go.Figure(
        go.Bar(
            x=df["shap_value"],
            y=df["feature"],
            orientation="h",
            marker=dict(color=colors),
            hovertemplate="<b>%{y}</b><br>SHAP Value: %{x:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text="Top 10 Feature Contributions (Signed SHAP Impact)", font=dict(size=14)),
        xaxis_title="SHAP Value (Positive pushes Anomaly, Negative pushes Normal)",
        yaxis_title="Feature",
        template="plotly_white",
        height=380,
        margin=dict(l=40, r=40, t=40, b=40),
    )
    return fig


def create_root_cause_prob_chart(ranked_causes: List[Dict[str, Any]]) -> go.Figure:
    """Create horizontal bar chart of predicted root-cause probabilities."""
    if not ranked_causes:
        return go.Figure()

    df = pd.DataFrame(ranked_causes)
    df["percentage"] = df["probability"] * 100.0
    df = df.sort_values("percentage", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=df["percentage"],
            y=df["cause"],
            orientation="h",
            marker=dict(color="#1f77b4"),
            text=df["percentage"].apply(lambda v: f"{v:.1f}%"),
            textposition="auto",
            hovertemplate="<b>%{y}</b>: %{x:.1f}% probability<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text="Probabilistic Root-Cause Candidates Ranking", font=dict(size=14)),
        xaxis_title="Candidate Probability (%)",
        yaxis_title="Cause Category",
        template="plotly_white",
        height=280,
        margin=dict(l=40, r=40, t=40, b=40),
    )
    return fig
