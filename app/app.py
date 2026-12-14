"""QoS Buddy — Intelligent 5G Network Diagnostics & Observability Dashboard.

Main Streamlit Application Entrypoint.
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional
import streamlit as st

# Streamlit's bootstrap automatically injects the script's directory (app/) into sys.path[0].
# This causes Python to resolve 'app' as the script file 'app/app.py' rather than the 'app' package,
# resulting in "ModuleNotFoundError: No module named 'app.views'; 'app' is not a package".
# Fix: Remove the script directory from sys.path and ensure the project root is at sys.path[0].
SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

while SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
if "" in sys.path and os.path.abspath(os.getcwd()) == SCRIPT_DIR:
    sys.path.remove("")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.views.diagnostics import render_diagnostics_page
from app.views.historical_comparison import render_historical_comparison_page
from app.views.model_info import render_model_info_page
from app.views.network_analysis import render_network_analysis_page
from app.views.overview import render_overview_page
from app.state import (
    load_demo_samples,
    load_diagnostic_engine,
    process_sample_data,
)
from src.data.loader import load_sample_batch
from src.utils.logging import get_logger

logger = get_logger(__name__)

# 1. Page Configuration
st.set_page_config(
    page_title="QoS Buddy — Intelligent 5G Network Diagnostics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main():
    # 2. Sidebar Branding & Navigation
    st.sidebar.title("📡 QoS Buddy")
    st.sidebar.caption("Intelligent 5G Cellular Telemetry Diagnostics & Root-Cause Observability")

    # Load diagnostic engine and reference demo samples
    with st.spinner("Initializing ML diagnostic models & reference database..."):
        report_generator, benchmarker, retriever, models_info = load_diagnostic_engine()
        demo_samples = load_demo_samples()

    if not models_info.get("models_ready", True):
        missing = ", ".join(models_info.get("missing_models", []))
        st.error(
            f"Required trained model artifacts were not found ({missing}).\n\n"
            "Run the training script from the repository root to generate them:\n"
            "```bash\npython scripts/train_baseline_experiments.py\n```"
        )
        return

    # Reference pool for historical retrieval
    retriever_pool = [entry["sample"] for entry in demo_samples] if demo_samples else []

    st.sidebar.divider()
    st.sidebar.subheader("📂 Sample & Scenario Selector")

    sample_source = st.sidebar.radio(
        "Select Telemetry Source:",
        ["Curated Scenarios (Instant)", "Upload Custom JSON Sample", "Stream Live TelecomTS Sample"],
        index=0,
    )

    active_sample: Optional[Dict[str, Any]] = None
    sample_label: str = "Unknown Sample"

    if sample_source == "Curated Scenarios (Instant)":
        if demo_samples:
            scenario_names = [s["scenario_name"] for s in demo_samples]
            selected_idx = st.sidebar.selectbox(
                "Choose Curated Incident Scenario:",
                range(len(scenario_names)),
                format_func=lambda i: scenario_names[i],
                index=0,
            )
            active_sample = demo_samples[selected_idx]["sample"]
            sample_label = demo_samples[selected_idx]["scenario_name"]
        else:
            st.sidebar.warning("No demo samples found in data/demo_samples.json.")

    elif sample_source == "Upload Custom JSON Sample":
        uploaded_file = st.sidebar.file_uploader("Upload sample JSON file (128 steps):", type=["json"])
        if uploaded_file is not None:
            try:
                active_sample = json.load(uploaded_file)
                sample_label = f"Uploaded Sample ({uploaded_file.name})"
            except Exception as e:
                st.sidebar.error(f"Failed to parse uploaded JSON: {e}")

    elif sample_source == "Stream Live TelecomTS Sample":
        st.sidebar.info("Stream a live 128-step telemetry sample directly from Hugging Face Hub.")
        live_file = st.sidebar.selectbox(
            "Target HF Chunk:",
            [
                "normal/mobile/File/processed/chunked.jsonl",
                "normal/stationary/Zone_A/congestion/File/processed/chunked.jsonl",
                "anomalous/jammer/File/processed/chunked.jsonl",
                "anomalous/synthetic/Zone_A/File/processed/chunked.jsonl",
            ],
            index=2,
        )
        if st.sidebar.button("Stream Live Sample from Hub"):
            with st.spinner("Fetching live sample from HF Hub..."):
                try:
                    fetched = load_sample_batch(data_files=live_file, num_samples=1)
                    if fetched:
                        st.session_state["live_sample"] = fetched[0]
                        st.sidebar.success("Successfully fetched live sample!")
                except Exception as e:
                    st.sidebar.error(f"Streaming error: {e}")

        if "live_sample" in st.session_state:
            active_sample = st.session_state["live_sample"]
            sample_label = f"Live Streamed ({live_file})"

    # Fallback to first demo sample if none active
    if active_sample is None and demo_samples:
        active_sample = demo_samples[0]["sample"]
        sample_label = demo_samples[0]["scenario_name"]

    if active_sample is None:
        st.error("No valid telemetry sample available. Please select or upload a sample.")
        return

    # Process sample into DataFrame and extract metadata
    df, ground_truth = process_sample_data(active_sample)

    # Generate complete Diagnostic Report
    report = report_generator.generate_report(active_sample)

    # Sidebar Quick Summary Indicator
    st.sidebar.divider()
    st.sidebar.subheader("⚡ Active Telemetry Status")
    health = report.get("overview", {}).get("health_score", 100.0)
    rating = report.get("overview", {}).get("health_rating", "Excellent")
    is_anom = report.get("overview", {}).get("is_anomaly", False)
    anom_conf = report.get("overview", {}).get("anomaly_confidence", 0.0)

    st.sidebar.metric("Health Score", f"{health:.1f} / 100", f"Rating: {rating}")
    if is_anom:
        st.sidebar.error(f"Anomaly: Detected ({anom_conf:.1f}%)")
    else:
        st.sidebar.success(f"Anomaly: Nominal (Risk: {anom_conf:.1f}%)")

    st.sidebar.caption(f"**Loaded:** {sample_label}")

    # Navigation Menu
    st.sidebar.divider()
    st.sidebar.subheader("🧭 Navigation")
    page_selection = st.sidebar.radio(
        "Select Dashboard View:",
        [
            "1. Executive Overview",
            "2. Network Telemetry Analysis",
            "3. Diagnostics & Explainability",
            "4. Historical Incident Comparison",
            "5. Model Information & Benchmarks",
        ],
        index=0,
    )

    st.sidebar.divider()
    st.sidebar.caption(
        "⚖️ **Integrity Notice:** QoS Buddy diagnoses reflect statistical model inference and "
        "TreeSHAP feature attributions. Correlations do not imply verified causal root causes."
    )

    # 3. Main Content Router
    if page_selection == "1. Executive Overview":
        render_overview_page(active_sample, df, report, ground_truth)
    elif page_selection == "2. Network Telemetry Analysis":
        render_network_analysis_page(active_sample, df, report, ground_truth)
    elif page_selection == "3. Diagnostics & Explainability":
        render_diagnostics_page(active_sample, df, report, ground_truth)
    elif page_selection == "4. Historical Incident Comparison":
        render_historical_comparison_page(active_sample, df, report, ground_truth, retriever_pool)
    elif page_selection == "5. Model Information & Benchmarks":
        render_model_info_page()


if __name__ == "__main__":
    main()
