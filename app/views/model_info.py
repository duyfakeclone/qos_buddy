"""Model Information & Research Integrity Page for QoS Buddy dashboard."""

import json
import os
import sys

# Ensure repository root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import streamlit as st


def render_model_info_page():
    """Render Model Information, Benchmark Metrics, and Research Integrity page."""
    st.markdown("## 📊 Model Information, Benchmarks & Methodology")
    st.markdown(
        "Complete experimental documentation, held-out evaluation benchmarks, "
        "training split configuration, and research integrity disclosures."
    )

    # 1. Model Architecture Overview
    st.markdown("### 1. Implemented Model Architecture")
    arch_df = pd.DataFrame([
        {
            "Task": "Binary Anomaly Detection (Primary)",
            "Model Architecture": "Gradient Boosted Decision Trees (LightGBM)",
            "Key Hyperparameters": "n_estimators=150, learning_rate=0.05, max_depth=5, scale_pos_weight balanced",
            "Explainability Engine": "TreeSHAP (exact Shapley contribution values)",
        },
        {
            "Task": "Root-Cause Classification",
            "Model Architecture": "Balanced Random Forest (12-class)",
            "Key Hyperparameters": "n_estimators=100, class_weight='balanced', max_depth=12",
            "Explainability Engine": "Class Probability Ranking & Feature Importance",
        },
        {
            "Task": "Statistical Outlier Voting (Baseline)",
            "Model Architecture": "Multivariate 3-Sigma / IQR Voting Filter",
            "Key Hyperparameters": "k_iqr=3.0 (median +/- 3*IQR per feature)",
            "Explainability Engine": "Direct Feature Outlier Violation Fraction",
        },
        {
            "Task": "Unsupervised Anomaly Detection",
            "Model Architecture": "Isolation Forest (Ensemble Tree Partitioning)",
            "Key Hyperparameters": "n_estimators=150, contamination=0.05, RobustScaler",
            "Explainability Engine": "Path Length Anomaly Score",
        },
        {
            "Task": "Subspace Reconstruction (Baseline)",
            "Model Architecture": "Principal Component Analysis (PCA)",
            "Key Hyperparameters": "n_components=0.95 (95% variance retained), RobustScaler",
            "Explainability Engine": "Reconstruction Residual Error per feature",
        },
    ])
    st.dataframe(arch_df, use_container_width=True, hide_index=True)

    st.divider()

    # 2. Benchmark Results on Held-Out Test Set
    st.markdown("### 2. Held-Out Test Set Evaluation Benchmarks")
    st.markdown(
        "Performance measured on the strictly held-out chunk-aware test split "
        "(stratified 35 samples/chunk across all 33 TelecomTS scenario files: "
        "759 train / 132 validation / 198 held-out test). The test set was kept "
        "completely isolated during threshold tuning and model selection."
    )

    csv_path = os.path.join(PROJECT_ROOT, "artifacts", "baseline_comparison.csv")
    if os.path.exists(csv_path):
        df_bench = pd.read_csv(csv_path)
        # Format metrics cleanly
        metric_cols = ["Precision", "Recall", "F1-Score", "PR-AUC", "ROC-AUC", "Specificity"]
        for c in metric_cols:
            if c in df_bench.columns:
                df_bench[c] = df_bench[c].apply(lambda v: f"{v*100:.2f}%")
        if "Threshold" in df_bench.columns:
            df_bench["Threshold"] = df_bench["Threshold"].apply(lambda v: f"{v:.4f}")

        st.dataframe(df_bench, use_container_width=True, hide_index=True)
    else:
        st.info("Benchmark comparison file not found.")

    st.caption("Note: PR-AUC (Precision-Recall Area Under Curve) is the primary metric due to the 3.86% dataset anomaly imbalance.")

    st.divider()

    # 3. Evaluation Split Strategy & Anti-Leakage Controls
    st.markdown("### 3. Evaluation Split Strategy & Anti-Leakage Controls")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Scenario-Aware Temporal Block Split")
        st.markdown(
            """
            - **Split Partition:** 70% Train, 15% Validation, 15% Held-Out Test.
            - **Chunk Isolation:** Partitions are established per contiguous `chunked.jsonl` recording session rather than random global shuffling.
            - **Temporal Buffer Gap:** A buffer gap of 3 consecutive 128-step windows separates Train, Validation, and Test blocks within each recording to eliminate auto-correlated temporal boundary leakage.
            """
        )

    with c2:
        st.markdown("#### Anti-Leakage Enforcement Policy")
        st.markdown(
            """
            - **Feature Isolation:** Ground truth and text leakage keys (`anomalies`, `description`, `QnA`, `troubleshooting_tickets`, and `statistics`) are strictly stripped before feature extraction via `enforce_feature_policy()`.
            - **Contextual Variables:** Metadata fields (`application`, `mobility`, `zone`, `congestion`) are restricted to cohort benchmarking and are never used as predictive features.
            """
        )

    st.divider()

    # 4. Feature Engineering Dictionary
    st.markdown("### 4. Feature Engineering Dictionary (200 Features)")
    st.markdown(
        "The feature extractor computes 200 interpretable statistical, temporal, and cross-channel features per 128-step sample from the 16 numerical KPI channels:"
    )
    st.markdown(
        """
        - **Central Tendency & Dispersion (16 × 5):** `mean`, `median`, `std`, `min`, `max`.
        - **Quantiles & Sparsity (16 × 4):** `q10`, `q90`, `iqr` (Interquartile Range), `zero_pct` (zero-inflated fraction).
        - **Temporal Dynamics (16 × 3):** `mad` (mean absolute first-order difference), `lag1_autocorr`, `trend_slope`.
        - **Traffic Burstiness (4 volume channels):** `burstiness` (Fano factor) for `TX_Bytes`, `RX_Bytes`, `UL_NumberOfPackets`, and `DL_NumberOfPackets`.
        - **Cross-KPI Engineered Ratios (4 features):** `cross_bler_product`, `cross_traffic_ratio`, `cross_prb_util_ratio`, and `cross_snr_rsrp_sum`.
        """
    )

    st.divider()

    # 5. Scientific Limitations & Engineering Standards
    st.markdown("### 5. Research Integrity & Operational Limitations")
    st.info(
        """
        **Important Operational Limitations:**
        1. **Attribution is NOT Physical Causality:** Shapley values measure mathematical feature attribution within the trained model, not verified physical or root causality on the cellular network.
        2. **Heuristic Severity & Health Ratings:** Health scores and severity tiers are operational heuristics based on 3GPP and transport boundaries; they are not ITU-T or 3GPP certified network standards.
        3. **Closed-World Label Space:** The root-cause classifier is trained on the 11 fault classes present in TelecomTS. Unseen novel failure modes in live telecommunication deployments will be flagged by the anomaly detector but will not have an exact matching root cause.
        """
    )
