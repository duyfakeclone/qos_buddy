"""Preprocessing pipeline for TelecomTS time-series KPI data."""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.data.validation import NUMERICAL_KPIS, PROTOCOL_KPIS, enforce_feature_policy
from src.utils.logging import get_logger

logger = get_logger(__name__)


def sample_to_dataframe(
    sample: Dict[str, Any],
    clean_leakage: bool = True,
    add_time_index: bool = True,
) -> pd.DataFrame:
    """Convert a single TelecomTS sample's KPI dictionary into a structured pandas DataFrame.

    Generates:
        - Exact timestamp index or column from start_time and sampling_rate (10 Hz -> 100ms intervals).
        - Relative elapsed time column 'elapsed_sec'.
        - Cleaned numeric columns.
        - Cleaned categorical protocol columns.

    Args:
        sample: Raw sample dictionary.
        clean_leakage: If True, passes sample through enforce_feature_policy.
        add_time_index: If True, sets pd.DatetimeIndex; otherwise keeps numeric RangeIndex.

    Returns:
        Structured pd.DataFrame of shape (seq_len, num_channels + time_cols).
    """
    clean_sample = enforce_feature_policy(sample) if clean_leakage else sample
    kpis = clean_sample.get("KPIs", {})
    if not kpis:
        raise ValueError("Sample contains no 'KPIs' data")

    # Construct base dictionary of channels
    data_dict: Dict[str, Any] = {}
    seq_len = None

    for col in NUMERICAL_KPIS:
        if col in kpis:
            arr = np.asarray(kpis[col], dtype=np.float64)
            data_dict[col] = arr
            if seq_len is None:
                seq_len = len(arr)

    for col in PROTOCOL_KPIS:
        if col in kpis:
            raw_vals = [str(v) if v is not None else "None" for v in kpis[col]]
            data_dict[col] = raw_vals
            if seq_len is None:
                seq_len = len(raw_vals)

    if seq_len is None or seq_len == 0:
        raise ValueError("Could not extract any KPI channels from sample")

    df = pd.DataFrame(data_dict)

    # Missing value handling for numeric columns
    for num_col in NUMERICAL_KPIS:
        if num_col in df.columns:
            # Check for NaN / inf
            mask_inf = np.isinf(df[num_col])
            if mask_inf.any():
                df.loc[mask_inf, num_col] = np.nan
            if df[num_col].isna().any():
                # Forward-fill then backward-fill, then fill remainder with 0.0
                df[num_col] = df[num_col].ffill().bfill().fillna(0.0)

    # Generate time coordinates
    sampling_rate = clean_sample.get("sampling_rate", 10)
    if not isinstance(sampling_rate, (int, float)) or sampling_rate <= 0:
        sampling_rate = 10.0

    step_seconds = 1.0 / float(sampling_rate)
    df["elapsed_sec"] = np.arange(seq_len) * step_seconds

    start_time_str = clean_sample.get("start_time")
    if start_time_str:
        try:
            start_dt = pd.to_datetime(start_time_str)
            # Create timestamp series
            delta_ms = int(step_seconds * 1000)
            timestamps = [start_dt + pd.Timedelta(milliseconds=i * delta_ms) for i in range(seq_len)]
            df["timestamp"] = timestamps
            if add_time_index:
                df = df.set_index("timestamp", drop=False)
        except Exception as e:
            logger.warning(f"Could not parse start_time '{start_time_str}': {e}")
            if add_time_index:
                df.index.name = "timestep"
    elif add_time_index:
        df.index.name = "timestep"

    return df


def encode_protocol_covariates(
    df: pd.DataFrame,
    protocol_cols: Optional[List[str]] = None,
    drop_original: bool = False,
) -> pd.DataFrame:
    """Encode categorical protocol channels (e.g. UL_Protocol, DL_Protocol) into dummy columns.

    Args:
        df: DataFrame containing protocol columns.
        protocol_cols: List of protocol columns to encode (defaults to PROTOCOL_KPIS).
        drop_original: Whether to drop the original string columns.

    Returns:
        DataFrame with added one-hot encoded columns (e.g., 'UL_Protocol_TCP').
    """
    if protocol_cols is None:
        protocol_cols = [c for c in PROTOCOL_KPIS if c in df.columns]

    encoded_df = df.copy()
    for col in protocol_cols:
        dummies = pd.get_dummies(encoded_df[col], prefix=col, dtype=np.float64)
        encoded_df = pd.concat([encoded_df, dummies], axis=1)
        if drop_original:
            encoded_df.drop(columns=[col], inplace=True)

    return encoded_df


def compute_scaling_statistics(
    df: pd.DataFrame,
    channels: Optional[List[str]] = None,
    method: str = "robust",
) -> Dict[str, Dict[str, float]]:
    """Compute per-channel scaling statistics from a reference DataFrame.

    Methods:
        - 'robust': Median and Interquartile Range (IQR). Resilient to anomaly spikes.
        - 'standard': Mean and Standard Deviation.
        - 'minmax': Minimum and Maximum.

    Args:
        df: Reference DataFrame.
        channels: Channels to compute stats for (defaults to numerical columns in df).
        method: Scaling technique ('robust', 'standard', 'minmax').

    Returns:
        Dict mapping channel_name -> {stat_name: value}.
    """
    if channels is None:
        channels = [c for c in NUMERICAL_KPIS if c in df.columns]

    stats: Dict[str, Dict[str, float]] = {}
    for ch in channels:
        series = df[ch].astype(np.float64)
        if method == "robust":
            median = float(series.median())
            q25 = float(series.quantile(0.25))
            q75 = float(series.quantile(0.75))
            iqr = q75 - q25
            scale = iqr if iqr > 1e-6 else 1.0
            stats[ch] = {"center": median, "scale": scale, "method": "robust"}
        elif method == "standard":
            mean = float(series.mean())
            std = float(series.std())
            scale = std if std > 1e-6 else 1.0
            stats[ch] = {"center": mean, "scale": scale, "method": "standard"}
        elif method == "minmax":
            vmin = float(series.min())
            vmax = float(series.max())
            rng = vmax - vmin
            scale = rng if rng > 1e-6 else 1.0
            stats[ch] = {"center": vmin, "scale": scale, "method": "minmax"}
        else:
            raise ValueError(f"Unknown scaling method '{method}'")

    return stats


def apply_scaling(
    df: pd.DataFrame,
    stats: Dict[str, Dict[str, float]],
) -> pd.DataFrame:
    """Apply precomputed scaling statistics to a KPI DataFrame.

    Formula:
        scaled = (val - center) / scale

    Args:
        df: Input DataFrame.
        stats: Scaling parameters dictionary generated by compute_scaling_statistics.

    Returns:
        Scaled DataFrame copy with updated numerical channels.
    """
    scaled_df = df.copy()
    for ch, p in stats.items():
        if ch in scaled_df.columns:
            center = p.get("center", 0.0)
            scale = p.get("scale", 1.0)
            if scale == 0:
                scale = 1.0
            scaled_df[ch] = (scaled_df[ch].astype(np.float64) - center) / scale

    return scaled_df


class TelecomPreprocessor:
    """Modular, reusable preprocessing engine for TelecomTS samples."""

    def __init__(
        self,
        scaling_method: str = "robust",
        encode_protocols: bool = False,
    ):
        """Initialize the preprocessor.

        Args:
            scaling_method: 'robust', 'standard', 'minmax', or None.
            encode_protocols: Whether to one-hot encode protocol columns.
        """
        self.scaling_method = scaling_method
        self.encode_protocols = encode_protocols
        self.fitted_stats: Optional[Dict[str, Dict[str, float]]] = None

    def fit(self, samples: List[Dict[str, Any]]) -> "TelecomPreprocessor":
        """Compute scaling parameters from a collection of normal reference samples.

        Args:
            samples: List of reference sample dictionaries.

        Returns:
            self
        """
        dfs = [sample_to_dataframe(s, clean_leakage=True) for s in samples]
        concat_df = pd.concat(dfs, ignore_index=True)
        if self.scaling_method:
            self.fitted_stats = compute_scaling_statistics(
                concat_df, method=self.scaling_method
            )
        return self

    def transform(self, sample: Dict[str, Any]) -> pd.DataFrame:
        """Transform a raw sample into a clean, preprocessed DataFrame.

        Args:
            sample: Raw sample dictionary.

        Returns:
            Preprocessed pandas DataFrame.
        """
        df = sample_to_dataframe(sample, clean_leakage=True)
        if self.encode_protocols:
            df = encode_protocol_covariates(df)
        if self.fitted_stats is not None:
            df = apply_scaling(df, self.fitted_stats)
        return df

    def fit_transform(self, samples: List[Dict[str, Any]]) -> List[pd.DataFrame]:
        """Fit on reference samples and transform all of them.

        Args:
            samples: List of sample dictionaries.

        Returns:
            List of preprocessed DataFrames.
        """
        self.fit(samples)
        return [self.transform(s) for s in samples]
