"""Data validation, schema checking, and target leakage prevention for TelecomTS."""

from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np

from src.utils.logging import get_logger

logger = get_logger(__name__)

NUMERICAL_KPIS: List[str] = [
    "RSRP",
    "DL_BLER",
    "DL_MCS",
    "UL_BLER",
    "UL_MCS",
    "UL_NPRB",
    "UL_SNR",
    "TX_Bytes",
    "RX_Bytes",
    "Estimated_UL_Buffer",
    "PRBs_DL_Current",
    "PRBs_UL_Current",
    "PRB_Utilization_DL",
    "PRB_Utilization_UL",
    "UL_NumberOfPackets",
    "DL_NumberOfPackets",
]

PROTOCOL_KPIS: List[str] = [
    "UL_Protocol",
    "DL_Protocol",
]

ALL_KPIS: List[str] = NUMERICAL_KPIS + PROTOCOL_KPIS

REQUIRED_SAMPLE_KEYS: Set[str] = {
    "start_time",
    "end_time",
    "sampling_rate",
    "KPIs",
}

LEAKAGE_KEYS: Set[str] = {
    "anomalies",
    "description",
    "QnA",
    "troubleshooting_tickets",
}


class ValidationError(Exception):
    """Raised when a sample fails schema or integrity validation."""
    pass


def validate_raw_sample(
    sample: Dict[str, Any],
    expected_seq_len: Optional[int] = 128,
    strict_channels: bool = True,
) -> bool:
    """Validate a raw TelecomTS sample against the expected schema.

    Checks:
        1. Presence of required top-level keys.
        2. Presence and type of 'KPIs' mapping.
        3. Presence of all 18 KPI channels (if strict_channels is True).
        4. Consistent sequence length across all KPI channels.
        5. Sampling rate validity.

    Args:
        sample: Raw sample dictionary.
        expected_seq_len: Expected length of each time series sequence (None to skip check).
        strict_channels: Whether all 18 known KPI channels must be present.

    Returns:
        True if valid.

    Raises:
        ValidationError: If any check fails.
    """
    if not isinstance(sample, dict):
        raise ValidationError(f"Sample must be a dict, got {type(sample)}")

    # 1. Top-level keys
    missing_top = REQUIRED_SAMPLE_KEYS - set(sample.keys())
    if missing_top:
        raise ValidationError(f"Missing required top-level keys: {sorted(missing_top)}")

    # 2. Sampling rate
    sampling_rate = sample.get("sampling_rate")
    if not isinstance(sampling_rate, (int, float)) or sampling_rate <= 0:
        raise ValidationError(f"Invalid sampling_rate: {sampling_rate}")

    # 3. KPIs dict
    kpis = sample.get("KPIs")
    if not isinstance(kpis, dict):
        raise ValidationError(f"'KPIs' must be a dict, got {type(kpis)}")

    # 4. Channel presence
    if strict_channels:
        missing_kpis = set(ALL_KPIS) - set(kpis.keys())
        if missing_kpis:
            raise ValidationError(f"Missing KPI channels: {sorted(missing_kpis)}")

    # 5. Sequence lengths and element validity
    inferred_len: Optional[int] = expected_seq_len
    for channel, values in kpis.items():
        if not isinstance(values, (list, tuple, np.ndarray)):
            raise ValidationError(
                f"KPI channel '{channel}' values must be a list/sequence, got {type(values)}"
            )
        current_len = len(values)
        if current_len == 0:
            raise ValidationError(f"KPI channel '{channel}' sequence is empty")
        if inferred_len is None:
            inferred_len = current_len
        elif current_len != inferred_len:
            raise ValidationError(
                f"Sequence length mismatch in KPI '{channel}': expected {inferred_len}, got {current_len}"
            )

    return True


def enforce_feature_policy(
    sample: Dict[str, Any],
    task: str = "anomaly_detection",
) -> Dict[str, Any]:
    """Strip all target leakage and explanatory fields to create an uncontaminated input sample.

    Removed fields:
        - 'anomalies' (contains ground truth exists, type, duration, affected KPIs, tickets)
        - 'description' (contains natural language summary of anomalies and values)
        - 'QnA' (contains Q&A pairs revealing diagnosis)
        - 'statistics' (summary statistics that may encode target behavior)
        - 'labels['anomaly_present']' (ground truth label)

    Allowed fields:
        - 'start_time', 'end_time', 'sampling_rate'
        - 'KPIs' (time series sequences)
        - Context metadata: 'labels' with only non-leaking fields ('zone', 'application', 'mobility', 'congestion')

    Args:
        sample: Raw sample dictionary.
        task: Diagnostic task name ('anomaly_detection', 'severity', 'root_cause').

    Returns:
        Sanitized sample dictionary strictly containing input features.
    """
    clean_sample: Dict[str, Any] = {
        "start_time": sample.get("start_time"),
        "end_time": sample.get("end_time"),
        "sampling_rate": sample.get("sampling_rate"),
        "KPIs": sample.get("KPIs", {}),
    }

    # Extract non-leaking contextual metadata if present
    if "labels" in sample and isinstance(sample["labels"], dict):
        raw_labels = sample["labels"]
        clean_context: Dict[str, Any] = {}
        for key in ["zone", "application", "mobility", "congestion"]:
            if key in raw_labels:
                clean_context[key] = raw_labels[key]
        clean_sample["context"] = clean_context
    else:
        clean_sample["context"] = {}

    return clean_sample


def extract_ground_truth(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Extract and standardize ground-truth target annotations from a sample for evaluation only.

    Standardizes string/boolean label inconsistencies (e.g. 'Yes'/'No' vs True/False).

    Args:
        sample: Raw TelecomTS sample dictionary.

    Returns:
        Dictionary containing standardized ground truth fields:
            - is_anomaly (bool)
            - anomaly_type (str or None)
            - anomaly_start (int or None)
            - anomaly_end (int or None)
            - affected_kpis (List[str])
            - root_cause_ticket (str or None)
            - contextual_labels (Dict[str, Any])
    """
    anom_info = sample.get("anomalies", {})
    labels_info = sample.get("labels", {})

    # Determine binary anomaly status
    is_anomaly = False
    if isinstance(anom_info, dict) and "exists" in anom_info:
        is_anomaly = bool(anom_info["exists"])
    elif isinstance(labels_info, dict) and "anomaly_present" in labels_info:
        val = str(labels_info["anomaly_present"]).strip().lower()
        is_anomaly = val in ("yes", "true", "1")

    # Anomaly type
    raw_type = ""
    if isinstance(anom_info, dict):
        raw_type = str(anom_info.get("type", "")).strip()
    anomaly_type: Optional[str] = raw_type if (raw_type and raw_type.lower() not in ("none", "")) else None

    # Anomaly duration
    duration = anom_info.get("anomaly_duration", {}) if isinstance(anom_info, dict) else {}
    start_idx = duration.get("start") if isinstance(duration, dict) else None
    end_idx = duration.get("end") if isinstance(duration, dict) else None

    # Affected KPIs
    raw_affected = anom_info.get("affected_kpis", []) if isinstance(anom_info, dict) else []
    affected_kpis: List[str] = [k for k in raw_affected if k and str(k).strip() != ""]

    # Troubleshooting tickets
    ticket = anom_info.get("troubleshooting_tickets") if isinstance(anom_info, dict) else None
    if isinstance(ticket, str) and not ticket.strip():
        ticket = None

    return {
        "is_anomaly": is_anomaly,
        "anomaly_type": anomaly_type,
        "anomaly_start": start_idx,
        "anomaly_end": end_idx,
        "affected_kpis": affected_kpis,
        "root_cause_ticket": ticket,
        "contextual_labels": {
            k: labels_info.get(k)
            for k in ["zone", "application", "mobility", "congestion"]
            if isinstance(labels_info, dict) and k in labels_info
        },
    }


def inspect_sample_stats(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Generate diagnostic structural statistics for a single sample.

    Args:
        sample: Raw sample.

    Returns:
        Summary dict containing sequence lengths, null counts, min/max for KPIs.
    """
    kpis = sample.get("KPIs", {})
    summary: Dict[str, Any] = {
        "start_time": sample.get("start_time"),
        "end_time": sample.get("end_time"),
        "sampling_rate": sample.get("sampling_rate"),
        "channel_count": len(kpis),
        "channels": {},
    }

    for ch, vals in kpis.items():
        arr = np.array(vals)
        ch_info: Dict[str, Any] = {
            "length": len(arr),
            "dtype": str(arr.dtype),
        }
        if np.issubdtype(arr.dtype, np.number):
            ch_info["null_count"] = int(np.isnan(arr).sum()) if arr.size > 0 else 0
            ch_info["min"] = float(np.nanmin(arr)) if arr.size > 0 else None
            ch_info["max"] = float(np.nanmax(arr)) if arr.size > 0 else None
            ch_info["mean"] = float(np.nanmean(arr)) if arr.size > 0 else None
        else:
            unique_vals = list(set(vals))
            ch_info["unique_values"] = unique_vals
        summary["channels"][ch] = ch_info

    return summary
