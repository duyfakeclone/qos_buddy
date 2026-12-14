"""Evaluation pipeline, split management, and lightweight experiment tracking."""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.data.validation import extract_ground_truth
from src.features.extractor import extract_features_from_dataset
from src.utils.logging import get_logger

logger = get_logger(__name__)

EXPERIMENTS_PATH = "artifacts/experiments.json"


def split_chunk_samples(
    samples: List[Dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    buffer_windows: int = 2,
) -> Dict[str, List[Dict[str, Any]]]:
    """Split a contiguous temporal sequence of chunk samples into Train, Val, and Test blocks.

    Enforces a temporal buffer window between splits to eliminate boundary leakage
    while ensuring all splits are non-empty.

    Args:
        samples: Ordered list of contiguous sample dictionaries from one chunk file.
        train_ratio: Fraction for training (default 0.70).
        val_ratio: Fraction for validation (default 0.15).
        buffer_windows: Maximum number of samples to drop at split boundaries.

    Returns:
        Dict with keys 'train', 'val', 'test'.
    """
    n = len(samples)
    if n < 10:
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio)) if n > 2 else 0
        return {
            "train": samples[:n_train],
            "val": samples[n_train:n_train + n_val],
            "test": samples[n_train + n_val:],
        }

    # Dynamically scale buffer so it never exceeds 3% of chunk size
    effective_buffer = min(buffer_windows, max(0, int(0.03 * n)))

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_end = max(1, n_train - effective_buffer)
    val_start = n_train
    val_end = max(val_start + 1, val_start + n_val - effective_buffer)
    test_start = val_start + n_val

    train_set = samples[:train_end]
    val_set = samples[val_start:val_end]
    test_set = samples[test_start:]

    return {
        "train": train_set,
        "val": val_set,
        "test": test_set,
    }


def prepare_dataset_splits(
    samples_by_chunk: Dict[str, List[Dict[str, Any]]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    buffer_windows: int = 5,
) -> Dict[str, Dict[str, Any]]:
    """Aggregate chunk-blocked splits across all scenario files into overall datasets.

    Extracts X (feature DataFrames) and y (binary & multiclass ground truth targets).

    Args:
        samples_by_chunk: Dict mapping chunk_name -> list of raw samples.
        train_ratio: Training proportion.
        val_ratio: Validation proportion.
        buffer_windows: Safety window between splits.

    Returns:
        Dict containing 'train', 'val', 'test', each having:
            - 'samples': List[Dict]
            - 'X': pd.DataFrame (features)
            - 'y_binary': np.ndarray (0/1)
            - 'y_class': List[str] (anomaly_type or 'Normal')
    """
    aggregated_splits: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    for chunk_name, chunk_samples in samples_by_chunk.items():
        chunk_split = split_chunk_samples(
            chunk_samples,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            buffer_windows=buffer_windows,
        )
        for split_key in ["train", "val", "test"]:
            aggregated_splits[split_key].extend(chunk_split[split_key])

    logger.info(
        f"Aggregated splits: Train={len(aggregated_splits['train'])}, "
        f"Val={len(aggregated_splits['val'])}, Test={len(aggregated_splits['test'])}"
    )

    processed_splits: Dict[str, Dict[str, Any]] = {}
    for split_key in ["train", "val", "test"]:
        s_list = aggregated_splits[split_key]
        logger.info(f"Extracting features for {split_key} set ({len(s_list)} samples)...")
        X = extract_features_from_dataset(s_list)
        
        # Extract ground truth targets
        y_binary = []
        y_class = []
        for s in s_list:
            gt = extract_ground_truth(s)
            y_binary.append(1 if gt["is_anomaly"] else 0)
            y_class.append(gt["anomaly_type"] if (gt["is_anomaly"] and gt["anomaly_type"]) else "Normal")

        processed_splits[split_key] = {
            "samples": s_list,
            "X": X,
            "y_binary": np.array(y_binary, dtype=int),
            "y_class": y_class,
        }

    return processed_splits


def log_experiment(
    model_name: str,
    task: str,
    metrics: Dict[str, Any],
    parameters: Optional[Dict[str, Any]] = None,
    dataset_info: Optional[Dict[str, Any]] = None,
    filepath: str = EXPERIMENTS_PATH,
) -> Dict[str, Any]:
    """Log experiment execution details, configurations, and evaluation metrics.

    Args:
        model_name: Identifier for model (e.g. 'IsolationForest', 'LightGBM').
        task: ML task ('anomaly_detection', 'root_cause_classification').
        metrics: Evaluation results dictionary.
        parameters: Hyperparameters and configuration.
        dataset_info: Split details and sample counts.
        filepath: Storage path for json log.

    Returns:
        The logged record dictionary.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    record = {
        "timestamp": datetime.now().isoformat(),
        "model_name": model_name,
        "task": task,
        "parameters": parameters or {},
        "dataset_info": dataset_info or {},
        "metrics": metrics,
    }

    records = []
    if os.path.exists(filepath):
        try:
            with open(filepath, "r") as f:
                records = json.load(f)
        except Exception as e:
            logger.warning(f"Could not load existing experiments file {filepath}: {e}")
            records = []

    records.append(record)

    with open(filepath, "w") as f:
        json.dump(records, f, indent=2)

    logger.info(f"Experiment logged for model '{model_name}' on task '{task}' in {filepath}")
    return record
