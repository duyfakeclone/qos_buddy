"""Data loading, validation, and preprocessing modules for QoS Buddy."""

from src.data.loader import (
    DEFAULT_CACHE_DIR,
    DEFAULT_REPO_ID,
    get_available_repo_files,
    load_representative_samples,
    load_sample_batch,
    load_telecom_dataset,
)
from src.data.preprocessing import (
    TelecomPreprocessor,
    apply_scaling,
    compute_scaling_statistics,
    encode_protocol_covariates,
    sample_to_dataframe,
)
from src.data.validation import (
    ALL_KPIS,
    NUMERICAL_KPIS,
    PROTOCOL_KPIS,
    ValidationError,
    enforce_feature_policy,
    extract_ground_truth,
    inspect_sample_stats,
    validate_raw_sample,
)

__all__ = [
    # Loader
    "DEFAULT_REPO_ID",
    "DEFAULT_CACHE_DIR",
    "load_telecom_dataset",
    "load_sample_batch",
    "load_representative_samples",
    "get_available_repo_files",
    # Validation
    "ALL_KPIS",
    "NUMERICAL_KPIS",
    "PROTOCOL_KPIS",
    "ValidationError",
    "validate_raw_sample",
    "enforce_feature_policy",
    "extract_ground_truth",
    "inspect_sample_stats",
    # Preprocessing
    "sample_to_dataframe",
    "encode_protocol_covariates",
    "compute_scaling_statistics",
    "apply_scaling",
    "TelecomPreprocessor",
]
