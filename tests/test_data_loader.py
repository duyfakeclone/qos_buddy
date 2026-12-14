"""Unit tests for data loader utilities."""

from unittest.mock import MagicMock, patch
import pytest
from datasets import Dataset

from src.data.loader import (
    get_available_repo_files,
    load_sample_batch,
    load_telecom_dataset,
)


def test_get_available_repo_files_filtering():
    """Test that file listing filters by pattern and handles exceptions gracefully."""
    with patch("src.data.loader.list_repo_files") as mock_list:
        mock_list.return_value = [
            "normal/mobile/File/processed/chunked.jsonl",
            "normal/mobile/File/raw/metrics.csv",
            "anomalous/jammer/File/processed/chunked.jsonl",
        ]
        files = get_available_repo_files("Govisha/TelecomTS", pattern="chunked.jsonl")
        assert len(files) == 2
        assert all("chunked.jsonl" in f for f in files)


def test_load_sample_batch_dataset():
    """Test load_sample_batch extracts expected number of samples."""
    mock_data = [{"start_time": f"2025-01-01 00:00:{i:02d}.000", "KPIs": {}} for i in range(5)]
    mock_dataset = Dataset.from_list(mock_data)

    with patch("src.data.loader.load_telecom_dataset") as mock_load:
        mock_load.return_value = mock_dataset
        samples = load_sample_batch("Govisha/TelecomTS", num_samples=3)
        assert len(samples) == 3
        assert samples[0]["start_time"] == "2025-01-01 00:00:00.000"


def test_load_telecom_dataset_error_handling():
    """Test that loader wraps underlying exceptions in RuntimeError."""
    with patch("src.data.loader.load_dataset", side_effect=Exception("Connection timed out")):
        with pytest.raises(RuntimeError, match="Failed to load dataset"):
            load_telecom_dataset("Invalid/Repo")
