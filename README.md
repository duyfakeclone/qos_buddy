# 📡 QoS Buddy — Intelligent 5G Network Diagnostics & Observability

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg)](https://streamlit.io/)
[![Models](https://img.shields.io/badge/Models-LightGBM%20%7C%20Random%20Forest-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![Dataset](https://img.shields.io/badge/Dataset-Govisha%2FTelecomTS-orange.svg)](https://huggingface.co/datasets/Govisha/TelecomTS)

**QoS Buddy** is a locally runnable 5G cellular network observability and diagnostic application built on the **TelecomTS** dataset (`Govisha/TelecomTS`, 32,000 multivariate 5G time-series recording sessions across 33 scenario files). It combines anomaly detection, probabilistic root-cause ranking, TreeSHAP KPI attribution, contextual cohort benchmarking, historical incident retrieval, and a 3GPP-aligned Network Health Score inside an interactive 5-page Streamlit console.

---

## 🌟 Key Capabilities

- **3GPP-Aligned Network Health Score ($0 - 100$):** Composite analytical rating evaluating physical radio link quality (UL SNR, RSRP), transmission reliability (DL/UL BLER relative to the 10% 3GPP OLLA baseline), buffer congestion, and ML anomaly risk.
- **Calibrated Anomaly Detection:** Supervised LightGBM detector trained on chunk-aware temporal blocks, achieving **99.79% PR-AUC** and **98.61% F1-Score** on strictly held-out test blocks.
- **Probabilistic Root-Cause Ranking:** Balanced 12-class Random Forest classifier ranking candidate failure modes (Jamming, Buffer Overflow, ModCod Degradation, Interference, Loss of Connectivity, etc.) with explicit probability distributions.
- **Exact TreeSHAP KPI Attribution:** Breaks each anomaly score down into signed Shapley feature contributions aggregated by physical KPI channel (e.g., `RSRP`, `DL_BLER`, `RX_Bytes`).
- **Contextual Cohort Benchmarking:** Compares telemetry against empirical operating cohorts sharing the same application (`File`, `YouTube`, `Twitch`) and mobility profile.
- **Historical Incident Retrieval:** Cosine similarity search over robustly scaled feature embeddings with deduplication to surface similar historical incidents.
- **Interactive 5-Page Streamlit Dashboard:** Executive Overview, Network Telemetry Analysis, Diagnostics & Explainability, Historical Incident Comparison, and Model Information & Benchmarks.

---

## 🚀 Quickstart

Pre-trained model artifacts (`artifacts/models/*.joblib`) and 22 curated TelecomTS demo scenarios (`data/demo_samples.json`) are included in this repository, so you can run the full dashboard **immediately offline** without downloading the dataset first.

### Prerequisites

- **Python 3.11+** (CPU-only is fully supported; no GPU required)
- `git` and `pip` (or `conda`)

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd qos_buddy
```

### 2. Create & Activate a Virtual Environment

Choose either **venv** (standard Python) or **Conda**:

**Option A — `venv` (Linux / macOS):**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Option A — `venv` (Windows PowerShell):**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

**Option B — Conda (all platforms):**
```bash
conda create -n qos-buddy python=3.11 -y
conda activate qos-buddy
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit Dashboard

```bash
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser. From the sidebar, you can switch between three telemetry input modes:

1. **Curated Scenarios (Instant — Offline):** Explore 22 pre-packaged normal and anomalous 5G scenarios with zero network latency.
2. **Upload Custom JSON Sample (Offline):** Upload your own 128-step TelecomTS-formatted JSON telemetry sample.
3. **Stream Live TelecomTS Sample (Online):** Stream fresh recording windows directly from `Govisha/TelecomTS` on Hugging Face Hub.

---

## 🧪 Running Tests

Run the unit and integration test suite (41 tests covering data loading, validation, preprocessing, feature extraction, models, health scoring, TreeSHAP attribution, evaluation, and UI components). Tests use synthetic/local data and run completely offline:

```bash
pytest
```

---

## 🔁 Reproducing Training, Demo Data & EDA

The repository ships with pre-trained models and pre-computed summaries. To regenerate them from `Govisha/TelecomTS` (requires an internet connection to Hugging Face Hub):

```bash
# 1. Retrain all 4 anomaly baselines + root-cause classifier and update benchmarks
#    Writes artifacts/models/*.joblib, artifacts/baseline_comparison.csv, artifacts/experiments.json
python scripts/train_baseline_experiments.py

# 2. Re-extract the 22 curated offline demo scenarios
#    Writes data/demo_samples.json
python scripts/prepare_demo_samples.py

# 3. Re-run exploratory data analysis and regenerate plots
#    Writes data/eda_summary.json and notebooks/figures/*.png
python scripts/run_eda_analysis.py
```

You can also inspect the full exploratory analysis directly in [notebooks/exploratory_analysis.ipynb](notebooks/exploratory_analysis.ipynb).

---

## 🏗️ System Architecture

```
                                  Hugging Face Hub
                                (Govisha/TelecomTS)
                                         │
                                [Data Loader & Cache]
                              (Streaming & Chunk Filter)
                                         │
                             [Validation & Anti-Leakage]
                             - 128 steps, 18 KPI channels
                             - enforce_feature_policy()
                                         │
                                [Data Preprocessing]
                             - 10 Hz relative timestamps
                             - Protocol one-hot encoding
                             - Robust scaling
                                         │
                                [Feature Extractor]
                       (200 statistical & temporal features)
                                         │
             ┌───────────────────────────┼───────────────────────────┐
             ▼                           ▼                           ▼
   [Supervised LightGBM]      [Random Forest Classifier]     [Analytical Scoring]
   - Anomaly Probability      - 12-Class Root Cause          - 3GPP Health Score
   - Baseline Comparisons     - Ranked Probabilities         - Heuristic Severity
             │                           │                           │
             ▼                           ▼                           ▼
      [KPI Attributor]         [Similar Case Retriever]    [Contextual Benchmarker]
     (TreeSHAP Engine)          (Cosine on Robust Feats)     (Cohort Percentiles)
             │                           │                           │
             └───────────────────────────┴───────────────────────────┘
                                         ▼
                            [Diagnostic Report Generator]
                                         │
           ┌─────────────────────────────┴─────────────────────────────┐
           ▼                                                           ▼
 [Streamlit UI Console]                                    [Automated NOC Briefing]
 1. Executive Overview                                     - Plain-language narrative
 2. Network Telemetry Analysis                             - Root cause & top drivers
 3. Diagnostics & Explainability                           - Integrity disclaimers
 4. Historical Incident Comparison
 5. Model Information & Benchmarks
```

---

## 📊 Measured Benchmark Evaluation

All baseline models were trained and evaluated on a stratified subset across all 33 TelecomTS scenario files (35 samples per chunk → **759 train / 132 validation / 198 held-out test**) using a chunk-aware temporal block split (70% train, 15% validation, 15% test with a 3-window temporal buffer gap between partitions). Decision thresholds were tuned exclusively on the validation split; the test partition remained strictly untouched.

| Anomaly Detection Baseline | Precision | Recall | F1-Score | PR-AUC (Primary) | ROC-AUC | Specificity |
|---|---|---|---|---|---|---|
| **Supervised LightGBM** | **98.61%** | **98.61%** | **98.61%** | **99.79%** | **99.88%** | **99.21%** |
| Statistical 3-Sigma / IQR Voting | 58.72% | 88.89% | 70.72% | 63.74% | 80.30% | 64.29% |
| PCA Reconstruction Error | 52.34% | 77.78% | 62.57% | 50.68% | 65.70% | 59.52% |
| Isolation Forest (Unsupervised) | 50.45% | 77.78% | 61.20% | 63.51% | 73.84% | 56.35% |

> **Class Imbalance Note:** Across the full 32,000-sample TelecomTS census, anomalous recordings account for **3.86%** of samples (1,235 anomalous vs. 30,765 normal). **PR-AUC** is therefore used as the primary metric rather than raw accuracy.

---

## 🔬 Extracted Feature Set (200 Features)

QoS Buddy extracts 200 statistical, temporal, and cross-channel features per 128-step telemetry window from the **16 numerical KPI channels** (`RSRP`, `UL_SNR`, `DL_BLER`, `DL_MCS`, `UL_BLER`, `UL_MCS`, `UL_NPRB`, `TX_Bytes`, `RX_Bytes`, `Estimated_UL_Buffer`, `PRBs_DL_Current`, `PRBs_UL_Current`, `PRB_Utilization_DL`, `PRB_Utilization_UL`, `UL_NumberOfPackets`, `DL_NumberOfPackets`):

- **Central Tendency & Dispersion (16 × 5 = 80):** `mean`, `median`, `std`, `min`, `max`.
- **Quantiles & Sparsity (16 × 4 = 64):** `q10`, `q90`, `iqr` (Interquartile Range), `zero_pct` (zero-inflated fraction).
- **Temporal Dynamics (16 × 3 = 48):** `mad` (mean absolute first-order difference), `lag1_autocorr`, `trend_slope`.
- **Traffic Burstiness (4 features):** Fano factor (`burstiness`) for `TX_Bytes`, `RX_Bytes`, `UL_NumberOfPackets`, and `DL_NumberOfPackets`.
- **Cross-KPI Engineered Ratios (4 features):** `cross_bler_product`, `cross_traffic_ratio`, `cross_prb_util_ratio`, and `cross_snr_rsrp_sum`.

---

## ⚖️ Scientific Disclaimers & Limitations

1. **Attribution Is Not Physical Causality:** TreeSHAP values quantify feature influence inside the trained tree ensemble. They reflect statistical association and model sensitivity, **not** verified physical root causality on live RAN hardware.
2. **Heuristic Health & Severity Ratings:** The Network Health Score and severity tiers (`Nominal`, `Mild`, `Moderate`, `Severe`, `Critical`) are transparent operational heuristics informed by 3GPP guidelines—they are **not** certified ITU-T or 3GPP standards.
3. **Closed-World Root-Cause Vocabulary:** The root-cause classifier is trained on the fault classes present in TelecomTS. Novel unseen fault types can be flagged by the anomaly detector, but cannot be assigned to out-of-vocabulary categories.
4. **Anti-Leakage Enforcement:** Ground-truth and text leakage keys (`anomalies`, `description`, `QnA`, `troubleshooting_tickets`, and `statistics`) are strictly stripped before feature extraction via `enforce_feature_policy()`.

---

## 📁 Repository Structure

```
qos_buddy/
├── app/                                # Streamlit User Interface
│   ├── app.py                          # Main application entrypoint & routing
│   ├── state.py                        # Model caching & sample preprocessing adapter
│   ├── components/                     # Reusable Plotly & metric components
│   │   ├── kpi_plots.py                # Time series, subplots, trendline scatter, correlation
│   │   ├── metrics_cards.py            # Health gauge dial, anomaly badge, severity pill
│   │   └── attribution_charts.py       # TreeSHAP bars & signed impact charts
│   └── views/                          # Five core dashboard pages
│       ├── overview.py                 # Executive health status & narrative
│       ├── network_analysis.py         # Detailed telemetry & cohort comparison
│       ├── diagnostics.py              # Root causes & TreeSHAP explainability
│       ├── historical_comparison.py    # Similar incident retrieval & overlay
│       └── model_info.py               # Benchmark tables & methodology
├── artifacts/                          # Persisted models, benchmarks & sample report
│   ├── baseline_comparison.csv         # Held-out test evaluation metrics
│   ├── experiments.json                # Full experiment metrics log
│   ├── sample_diagnostic_report.json   # Example structured diagnostic report
│   └── models/                         # Pre-trained model artifacts (.joblib)
├── configs/
│   └── config.yaml                     # Default dataset, KPI, and model configuration
├── data/
│   ├── cache/                          # Local Hugging Face cache directory (gitignored)
│   ├── demo_samples.json               # 22 curated TelecomTS scenarios for offline demo
│   └── eda_summary.json                # EDA statistical summary census
├── notebooks/
│   ├── exploratory_analysis.ipynb      # Exploratory data analysis notebook
│   └── figures/                        # Generated EDA figures
├── scripts/                            # Reproducible data & training scripts
│   ├── train_baseline_experiments.py   # Training & held-out benchmark pipeline
│   ├── prepare_demo_samples.py         # Curated demo sample extraction script
│   └── run_eda_analysis.py             # EDA statistical analysis & plotting script
├── src/                                # Core ML & Analytical Engine
│   ├── data/                           # Loader, schema validation, preprocessing
│   ├── features/                       # 200-feature extraction engine
│   ├── models/                         # Anomaly detection, root-cause classifier, severity
│   ├── scoring/                        # 3GPP-aligned health scoring
│   ├── diagnostics/                    # TreeSHAP attribution, retrieval, reporting
│   ├── evaluation/                     # Evaluation metrics & temporal block splitting
│   └── utils/                          # Structured logging utilities
├── tests/                              # Unit & integration test suite (41 tests)
├── pyproject.toml                      # Pytest configuration
├── requirements.txt                    # Python dependencies
└── README.md                           # Documentation & setup guide
```

---

## 📚 Data Attribution

- **Dataset:** [Govisha/TelecomTS](https://huggingface.co/datasets/Govisha/TelecomTS) (licensed under CC-BY 4.0).
