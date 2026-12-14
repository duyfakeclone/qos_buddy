"""Dataset loader module for TelecomTS using Hugging Face datasets API.

Provides modular, robust utilities for downloading, caching, streaming,
and loading TelecomTS data samples without UI dependencies.
"""

from typing import Any, Dict, Generator, Iterator, List, Optional, Union
import os
from datasets import Dataset, IterableDataset, load_dataset
from huggingface_hub import list_repo_files

from src.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_REPO_ID = "Govisha/TelecomTS"
DEFAULT_CACHE_DIR = "data/cache"


def get_available_repo_files(
    repo_id: str = DEFAULT_REPO_ID,
    pattern: str = "chunked.jsonl",
) -> List[str]:
    """Retrieve list of matching files from the remote Hugging Face repository.

    Args:
        repo_id: Hugging Face dataset repository identifier.
        pattern: Substring to filter filenames (default: 'chunked.jsonl').

    Returns:
        List of relative repository paths matching pattern.
    """
    try:
        files = list_repo_files(repo_id, repo_type="dataset")
        matched = [f for f in files if pattern in f]
        logger.info(f"Found {len(matched)} files matching '{pattern}' in {repo_id}")
        return sorted(matched)
    except Exception as exc:
        logger.error(f"Failed to list files from {repo_id}: {exc}")
        raise RuntimeError(f"Unable to retrieve file list from {repo_id}: {exc}") from exc


def load_telecom_dataset(
    repo_id: str = DEFAULT_REPO_ID,
    split: Optional[str] = "train",
    data_files: Optional[Union[str, List[str]]] = None,
    streaming: bool = False,
    cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
) -> Union[Dataset, IterableDataset, Dict[str, Any]]:
    """Load TelecomTS dataset or a subset via Hugging Face datasets API.

    Args:
        repo_id: Hugging Face dataset identifier.
        split: Split name (default 'train'). If None, returns DatasetDict.
        data_files: Specific file or list of files (e.g. 'normal/mobile/File/processed/chunked.jsonl').
        streaming: If True, returns an IterableDataset to avoid loading all into memory.
        cache_dir: Local directory for Hugging Face cache.

    Returns:
        Dataset, IterableDataset, or DatasetDict.

    Raises:
        RuntimeError: If dataset loading fails.
    """
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    logger.info(
        f"Loading dataset '{repo_id}' (split={split}, data_files={data_files}, streaming={streaming}, cache_dir={cache_dir})"
    )

    try:
        kwargs: Dict[str, Any] = {
            "path": repo_id,
            "streaming": streaming,
        }
        if split is not None:
            kwargs["split"] = split
        if data_files is not None:
            kwargs["data_files"] = data_files
        if cache_dir is not None:
            kwargs["cache_dir"] = cache_dir

        dataset = load_dataset(**kwargs)
        return dataset
    except Exception as exc:
        logger.error(f"Error loading dataset from {repo_id}: {exc}")
        raise RuntimeError(f"Failed to load dataset '{repo_id}': {exc}") from exc


def load_sample_batch(
    repo_id: str = DEFAULT_REPO_ID,
    data_files: Optional[Union[str, List[str]]] = None,
    num_samples: int = 10,
    split: str = "train",
    cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
) -> List[Dict[str, Any]]:
    """Efficiently load a small batch of raw samples without downloading the full dataset.

    Args:
        repo_id: Hugging Face dataset identifier.
        data_files: Specific file path or None to stream from repo.
        num_samples: Number of samples to fetch.
        split: Split name.
        cache_dir: Cache directory path.

    Returns:
        List of raw sample dictionaries.
    """
    logger.info(f"Loading {num_samples} samples from {repo_id}...")
    dataset = load_telecom_dataset(
        repo_id=repo_id,
        split=split,
        data_files=data_files,
        streaming=True,
        cache_dir=cache_dir,
    )

    samples: List[Dict[str, Any]] = []
    if isinstance(dataset, IterableDataset):
        iterator = iter(dataset)
        for _ in range(num_samples):
            try:
                sample = next(iterator)
                samples.append(sample)
            except StopIteration:
                break
    elif isinstance(dataset, Dataset):
        limit = min(num_samples, len(dataset))
        for idx in range(limit):
            samples.append(dataset[idx])

    logger.info(f"Successfully loaded {len(samples)} samples.")
    return samples


def load_representative_samples(
    repo_id: str = DEFAULT_REPO_ID,
    n_normal: int = 3,
    n_anomalous: int = 3,
    cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
) -> Dict[str, List[Dict[str, Any]]]:
    """Retrieve a balanced set of representative normal and anomalous samples.

    Uses specific chunk files to avoid downloading all 99 chunks.

    Args:
        repo_id: Hugging Face dataset identifier.
        n_normal: Number of normal samples to collect.
        n_anomalous: Number of anomalous samples to collect.
        cache_dir: Cache directory path.

    Returns:
        Dict with keys 'normal' and 'anomalous', containing lists of raw samples.
    """
    normal_files = [
        "normal/mobile/File/processed/chunked.jsonl",
        "normal/mobile/YouTube/processed/chunked.jsonl",
    ]
    anomalous_files = [
        "anomalous/jammer/File/processed/chunked.jsonl",
        "anomalous/synthetic/Zone_A/File/processed/chunked.jsonl",
    ]

    normal_samples: List[Dict[str, Any]] = []
    for f in normal_files:
        if len(normal_samples) >= n_normal:
            break
        try:
            batch = load_sample_batch(
                repo_id=repo_id,
                data_files=f,
                num_samples=n_normal - len(normal_samples),
                cache_dir=cache_dir,
            )
            normal_samples.extend(batch)
        except Exception as e:
            logger.warning(f"Could not load normal file {f}: {e}")

    anomalous_samples: List[Dict[str, Any]] = []
    for f in anomalous_files:
        if len(anomalous_samples) >= n_anomalous:
            break
        try:
            batch = load_sample_batch(
                repo_id=repo_id,
                data_files=f,
                num_samples=n_anomalous - len(anomalous_samples),
                cache_dir=cache_dir,
            )
            anomalous_samples.extend(batch)
        except Exception as e:
            logger.warning(f"Could not load anomalous file {f}: {e}")

    return {
        "normal": normal_samples[:n_normal],
        "anomalous": anomalous_samples[:n_anomalous],
    }
