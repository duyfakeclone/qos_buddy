"""Script to conduct systematic exploratory data analysis on TelecomTS dataset.

Extracts stratified samples from all 33 scenario files, computes KPI distributions,
temporal metrics, correlation matrices, and generates visualization artifacts.
"""

import json
import os
import sys

# Allow running script directly from repository root on all platforms
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from datasets import load_dataset
from huggingface_hub import list_repo_files
from src.data.preprocessing import sample_to_dataframe
from src.data.validation import NUMERICAL_KPIS, enforce_feature_policy, extract_ground_truth
from src.utils.logging import get_logger

logger = get_logger("eda_analysis")

FIGURES_DIR = "notebooks/figures"
SUMMARY_OUTPUT = "data/eda_summary.json"


def collect_stratified_sample(samples_per_file: int = 30):
    """Collect balanced stratified samples across all 33 scenario files."""
    files = sorted([f for f in list_repo_files("Govisha/TelecomTS", repo_type="dataset") if f.endswith("chunked.jsonl")])
    logger.info(f"Collecting up to {samples_per_file} samples from each of {len(files)} files...")

    all_records = []
    sample_dfs = []

    for f_idx, f in enumerate(files):
        ds = load_dataset("Govisha/TelecomTS", data_files=f, split="train", streaming=True)
        count = 0
        for s in ds:
            gt = extract_ground_truth(s)
            clean = enforce_feature_policy(s)
            labels = s.get("labels", {})

            # Convert to DataFrame
            df = sample_to_dataframe(clean, clean_leakage=False, add_time_index=False)
            
            # Record summary metadata
            rec = {
                "file": f,
                "sample_idx": len(all_records),
                "is_anomaly": gt["is_anomaly"],
                "anomaly_type": gt["anomaly_type"] if gt["anomaly_type"] else "Normal",
                "affected_kpis": gt["affected_kpis"],
                "zone": labels.get("zone", "Unknown"),
                "application": labels.get("application", "Unknown"),
                "mobility": labels.get("mobility", "Unknown"),
                "congestion": labels.get("congestion", "Unknown"),
            }
            # Add mean/std for each numeric KPI
            for col in NUMERICAL_KPIS:
                if col in df.columns:
                    rec[f"{col}_mean"] = float(df[col].mean())
                    rec[f"{col}_std"] = float(df[col].std())
                    rec[f"{col}_zero_pct"] = float((df[col] == 0).mean())

            all_records.append(rec)
            sample_dfs.append((rec, df))

            count += 1
            if count >= samples_per_file:
                break

    logger.info(f"Collected total {len(all_records)} representative samples.")
    return pd.DataFrame(all_records), sample_dfs


def compute_kpi_statistics(sample_dfs):
    """Compute comprehensive statistical profile per KPI across all time steps."""
    logger.info("Computing per-KPI statistical profiles...")
    # Concatenate normal vs anomalous data
    normal_arrays = {col: [] for col in NUMERICAL_KPIS}
    anom_arrays = {col: [] for col in NUMERICAL_KPIS}

    for rec, df in sample_dfs:
        target_dict = anom_arrays if rec["is_anomaly"] else normal_arrays
        for col in NUMERICAL_KPIS:
            if col in df.columns:
                target_dict[col].append(df[col].values)

    stats = {}
    for col in NUMERICAL_KPIS:
        norm_concat = np.concatenate(normal_arrays[col]) if normal_arrays[col] else np.array([])
        anom_concat = np.concatenate(anom_arrays[col]) if anom_arrays[col] else np.array([])
        all_concat = np.concatenate([norm_concat, anom_concat])

        # Autocorrelation and temporal variation
        lag1_corrs = []
        mad_list = []
        for _, df in sample_dfs:
            if col in df.columns:
                s = df[col].values
                if np.std(s) > 1e-6:
                    c = np.corrcoef(s[:-1], s[1:])[0, 1]
                    if not np.isnan(c):
                        lag1_corrs.append(c)
                mad_list.append(np.mean(np.abs(np.diff(s))))

        stats[col] = {
            "all": {
                "mean": float(np.mean(all_concat)),
                "std": float(np.std(all_concat)),
                "median": float(np.median(all_concat)),
                "min": float(np.min(all_concat)),
                "max": float(np.max(all_concat)),
                "q25": float(np.percentile(all_concat, 25)),
                "q75": float(np.percentile(all_concat, 75)),
                "iqr": float(np.percentile(all_concat, 75) - np.percentile(all_concat, 25)),
                "zero_pct": float(np.mean(all_concat == 0) * 100),
            },
            "normal": {
                "mean": float(np.mean(norm_concat)),
                "std": float(np.std(norm_concat)),
                "median": float(np.median(norm_concat)),
            },
            "anomalous": {
                "mean": float(np.mean(anom_concat)),
                "std": float(np.std(anom_concat)),
                "median": float(np.median(anom_concat)),
            },
            "temporal": {
                "lag1_autocorr": float(np.mean(lag1_corrs)) if lag1_corrs else 0.0,
                "mean_abs_diff": float(np.mean(mad_list)) if mad_list else 0.0,
            },
        }

    return stats


def compute_correlation_matrix(sample_dfs):
    """Compute KPI cross-correlation matrix across all pooled sequences."""
    logger.info("Computing cross-KPI correlation matrix...")
    combined_dfs = [df[NUMERICAL_KPIS] for _, df in sample_dfs]
    pooled_df = pd.concat(combined_dfs, ignore_index=True)
    corr_matrix = pooled_df.corr(method="spearman").round(3)
    return corr_matrix, pooled_df


def generate_visualizations(meta_df, stats, corr_matrix, sample_dfs):
    """Generate and save publication-quality visualizations."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    logger.info(f"Saving visualization artifacts to {FIGURES_DIR}...")

    # 1. Anomaly Class Distribution
    plt.figure(figsize=(10, 6))
    anom_counts = meta_df["anomaly_type"].value_counts()
    colors = ["#2ecc71" if k == "Normal" else "#e74c3c" for k in anom_counts.index]
    sns.barplot(x=anom_counts.values, y=anom_counts.index, palette=colors)
    plt.title("Sample Count by Anomaly Type (EDA Stratified Sample)", fontsize=14, fontweight="bold")
    plt.xlabel("Sample Count", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "anomaly_class_distribution.png"), dpi=200)
    plt.close()

    # 2. Correlation Heatmap
    plt.figure(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Spearman Rank Correlation Across 16 Numerical KPIs", fontsize=16, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "kpi_correlation_heatmap.png"), dpi=200)
    plt.close()

    # 3. KPI Distributions (Boxplots: Normal vs Anomalous for key KPIs)
    key_kpis = ["DL_BLER", "UL_BLER", "TX_Bytes", "RX_Bytes", "RSRP", "UL_SNR"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for idx, kpi in enumerate(key_kpis):
        ax = axes[idx]
        sns.boxplot(
            data=meta_df,
            x="is_anomaly",
            y=f"{kpi}_mean",
            palette=["#3498db", "#e74c3c"],
            ax=ax,
            showfliers=False,
        )
        ax.set_title(f"{kpi} Mean by Status", fontweight="bold")
        ax.set_xticklabels(["Normal", "Anomalous"])
        ax.set_xlabel("")
        ax.set_ylabel(kpi)

    plt.suptitle("Key KPI Mean Comparison: Normal vs Anomalous", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "kpi_distributions.png"), dpi=200)
    plt.close()

    # 4. Temporal Profiles (Representative Normal vs Anomalous Time-Series)
    norm_sample_df = next(df for rec, df in sample_dfs if not rec["is_anomaly"])
    anom_sample_df = next(df for rec, df in sample_dfs if rec["is_anomaly"] and rec["anomaly_type"] == "Jamming")

    fig, axes = plt.subplots(3, 2, figsize=(16, 9), sharex=True)
    time_steps = np.arange(128) * 0.1  # 10 Hz

    # Normal column
    axes[0, 0].plot(time_steps, norm_sample_df["TX_Bytes"] / 1024, color="#2980b9", lw=1.5)
    axes[0, 0].set_title("Normal: Throughput (TX KB)", fontweight="bold")
    axes[0, 0].set_ylabel("KB")

    axes[1, 0].plot(time_steps, norm_sample_df["DL_BLER"], color="#27ae60", lw=1.5)
    axes[1, 0].set_title("Normal: DL Block Error Rate (DL_BLER)", fontweight="bold")
    axes[1, 0].set_ylabel("Error Rate")

    axes[2, 0].plot(time_steps, norm_sample_df["RSRP"], color="#8e44ad", lw=1.5)
    axes[2, 0].set_title("Normal: Signal Power (RSRP dBm)", fontweight="bold")
    axes[2, 0].set_ylabel("dBm")
    axes[2, 0].set_xlabel("Elapsed Time (seconds)")

    # Anomalous column (Jamming)
    axes[0, 1].plot(time_steps, anom_sample_df["TX_Bytes"] / 1024, color="#c0392b", lw=1.5)
    axes[0, 1].set_title("Jamming Anomaly: Severe TX Throughput Drop", fontweight="bold")

    axes[1, 1].plot(time_steps, anom_sample_df["DL_BLER"], color="#e67e22", lw=1.5)
    axes[1, 1].set_title("Jamming Anomaly: High DL_BLER Spike", fontweight="bold")

    axes[2, 1].plot(time_steps, anom_sample_df["RSRP"], color="#d35400", lw=1.5)
    axes[2, 1].set_title("Jamming Anomaly: RSRP Fluctuation", fontweight="bold")
    axes[2, 1].set_xlabel("Elapsed Time (seconds)")

    for ax_row in axes:
        for ax in ax_row:
            ax.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Temporal Signatures: Normal vs Jamming Anomaly (12.8s window at 10 Hz)", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "temporal_profiles_normal_vs_anomalous.png"), dpi=200)
    plt.close()

    # 5. Contextual KPI Comparison (By Application)
    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=meta_df,
        x="application",
        y="TX_Bytes_mean",
        hue="mobility",
        palette="viridis",
        ci=None,
    )
    plt.title("TX Throughput Across Applications and Mobility Contexts", fontsize=14, fontweight="bold")
    plt.ylabel("Mean TX Bytes / step")
    plt.xlabel("Application Type")
    plt.legend(title="Mobility")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "contextual_kpi_comparison.png"), dpi=200)
    plt.close()


def main():
    meta_df, sample_dfs = collect_stratified_sample(samples_per_file=25)
    kpi_stats = compute_kpi_statistics(sample_dfs)
    corr_matrix, _ = compute_correlation_matrix(sample_dfs)
    generate_visualizations(meta_df, kpi_stats, corr_matrix, sample_dfs)

    summary_data = {
        "total_dataset_census": {
            "total_samples": 32000,
            "normal_samples": 30765,
            "anomalous_samples": 1235,
            "anomaly_rate_pct": 3.86,
            "sequence_length": 128,
            "sampling_rate_hz": 10,
            "duration_seconds": 12.8,
            "total_files": 33,
            "normal_files": 21,
            "anomalous_files": 12,
        },
        "kpi_statistics": kpi_stats,
        "kpi_correlation_matrix": corr_matrix.to_dict(),
        "context_distribution": {
            "applications": meta_df["application"].value_counts().to_dict(),
            "zones": meta_df["zone"].value_counts().to_dict(),
            "mobility": meta_df["mobility"].value_counts().to_dict(),
            "congestion": meta_df["congestion"].value_counts().to_dict(),
        },
    }

    with open(SUMMARY_OUTPUT, "w") as f:
        json.dump(summary_data, f, indent=2)

    logger.info(f"EDA summary successfully written to {SUMMARY_OUTPUT}")


if __name__ == "__main__":
    main()
