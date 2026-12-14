"""Feature extraction module for TelecomTS time-series KPI samples.

Extracts statistical, temporal, and traffic-dynamics features from the 16 numerical
KPI channels while strictly avoiding target leakage.
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from src.data.preprocessing import sample_to_dataframe
from src.data.validation import NUMERICAL_KPIS, enforce_feature_policy
from src.utils.logging import get_logger

logger = get_logger(__name__)


def extract_single_channel_features(series: np.ndarray, channel_name: str) -> Dict[str, float]:
    """Compute statistical and temporal features for a single 1D KPI sequence.

    Args:
        series: 1D numpy array of observations (e.g. length 128).
        channel_name: Name of the KPI channel.

    Returns:
        Dictionary mapping feature_name -> float value.
    """
    if len(series) == 0:
        return {}

    # Handle any potential NaNs or Infs gracefully
    clean_s = np.nan_to_num(series, nan=0.0, posinf=0.0, neginf=0.0)
    n = len(clean_s)

    # 1. Central Tendency
    mean_val = float(np.mean(clean_s))
    median_val = float(np.median(clean_s))

    # 2. Dispersion & Extremes
    std_val = float(np.std(clean_s))
    min_val = float(np.min(clean_s))
    max_val = float(np.max(clean_s))

    # 3. Quantiles & Shape
    q10 = float(np.percentile(clean_s, 10))
    q25 = float(np.percentile(clean_s, 25))
    q75 = float(np.percentile(clean_s, 75))
    q90 = float(np.percentile(clean_s, 90))
    iqr = q75 - q25
    zero_pct = float(np.mean(clean_s == 0.0))

    # 4. Temporal Dynamics
    diffs = np.diff(clean_s)
    mean_abs_diff = float(np.mean(np.abs(diffs))) if len(diffs) > 0 else 0.0

    # Lag-1 Autocorrelation
    if std_val > 1e-6 and n > 2:
        centered = clean_s - mean_val
        autocorr = float(np.dot(centered[:-1], centered[1:]) / (np.dot(centered, centered) + 1e-9))
    else:
        autocorr = 0.0

    # Linear trend slope (delta / timestep)
    t = np.arange(n)
    t_centered = t - np.mean(t)
    denom = np.dot(t_centered, t_centered)
    slope = float(np.dot(t_centered, clean_s) / (denom + 1e-9)) if denom > 0 else 0.0

    feats = {
        f"{channel_name}_mean": mean_val,
        f"{channel_name}_median": median_val,
        f"{channel_name}_std": std_val,
        f"{channel_name}_min": min_val,
        f"{channel_name}_max": max_val,
        f"{channel_name}_q10": q10,
        f"{channel_name}_q90": q90,
        f"{channel_name}_iqr": iqr,
        f"{channel_name}_zero_pct": zero_pct,
        f"{channel_name}_mad": mean_abs_diff,
        f"{channel_name}_lag1_autocorr": autocorr,
        f"{channel_name}_trend_slope": slope,
    }

    # 5. Traffic Burstiness (Fano Factor) for volume channels
    if any(k in channel_name for k in ["Bytes", "Packets"]):
        burstiness = float((std_val ** 2) / (abs(mean_val) + 1e-6))
        feats[f"{channel_name}_burstiness"] = burstiness

    return feats


def extract_features_from_sample(
    sample: Union[Dict[str, Any], pd.DataFrame],
    channels: Optional[List[str]] = None,
    include_cross_kpi: bool = True,
) -> Dict[str, float]:
    """Extract a comprehensive feature dictionary from a single sample.

    Args:
        sample: Either a raw sample dict or a preprocessed pandas DataFrame.
        channels: Specific channels to extract (defaults to NUMERICAL_KPIS).
        include_cross_kpi: Whether to include cross-KPI ratios.

    Returns:
        Flat dictionary of extracted numeric features.
    """
    if channels is None:
        channels = NUMERICAL_KPIS

    if isinstance(sample, dict):
        clean_sample = enforce_feature_policy(sample)
        df = sample_to_dataframe(clean_sample, clean_leakage=False, add_time_index=False)
    elif isinstance(sample, pd.DataFrame):
        df = sample
    else:
        raise TypeError(f"Expected dict or pd.DataFrame, got {type(sample)}")

    features: Dict[str, float] = {}

    # Extract per-channel features
    for ch in channels:
        if ch in df.columns:
            ch_feats = extract_single_channel_features(df[ch].values, ch)
            features.update(ch_feats)

    # Cross-KPI engineered ratios
    if include_cross_kpi:
        dl_bler = features.get("DL_BLER_mean", 0.0)
        ul_bler = features.get("UL_BLER_mean", 0.0)
        features["cross_bler_product"] = float(np.sqrt(max(dl_bler, 0.0) * max(ul_bler, 0.0)))

        tx_bytes = features.get("TX_Bytes_mean", 0.0)
        rx_bytes = features.get("RX_Bytes_mean", 0.0)
        features["cross_traffic_ratio"] = float((tx_bytes + 1.0) / (rx_bytes + 1.0))

        dl_util = features.get("PRB_Utilization_DL_mean", 0.0)
        ul_util = features.get("PRB_Utilization_UL_mean", 0.0)
        features["cross_prb_util_ratio"] = float((dl_util + 0.1) / (ul_util + 0.1))

        ul_snr = features.get("UL_SNR_mean", 0.0)
        rsrp = features.get("RSRP_mean", 0.0)
        features["cross_snr_rsrp_sum"] = float(ul_snr + abs(rsrp) / 10.0)

    return features


def extract_features_from_dataset(
    samples: List[Dict[str, Any]],
    channels: Optional[List[str]] = None,
    include_cross_kpi: bool = True,
) -> pd.DataFrame:
    """Extract feature vectors from a list of samples into a structured DataFrame.

    Args:
        samples: List of raw sample dictionaries.
        channels: Channels to extract.
        include_cross_kpi: Whether to include cross-KPI features.

    Returns:
        Pandas DataFrame of shape (n_samples, n_features).
    """
    rows = [
        extract_features_from_sample(s, channels=channels, include_cross_kpi=include_cross_kpi)
        for s in samples
    ]
    df_features = pd.DataFrame(rows)
    return df_features
