"""Script to extract a curated set of representative TelecomTS demo samples.

Saves diverse normal and anomalous samples into data/demo_samples.json for
fast, deterministic UI loading and offline demonstrations.
"""

import json
import os
import sys
from typing import Any, Dict, List

# Allow running script directly from repository root on all platforms
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.loader import load_sample_batch
from src.data.validation import extract_ground_truth
from src.utils.logging import get_logger

logger = get_logger(__name__)

TARGET_FILES = [
    # Normal scenarios across applications and mobility
    ("normal/mobile/File/processed/chunked.jsonl", 2, "Normal Mobile (File Transfer)"),
    ("normal/mobile/YouTube/processed/chunked.jsonl", 2, "Normal Mobile (Video Streaming)"),
    ("normal/mobile/Twitch/processed/chunked.jsonl", 2, "Normal Mobile (Live Streaming)"),
    ("normal/stationary/Zone_A/congestion/File/processed/chunked.jsonl", 2, "Normal Stationary (Congested File)"),
    ("normal/stationary/Zone_A/no_congestion/File/processed/chunked.jsonl", 2, "Normal Stationary (Uncongested File)"),
    # Anomaly scenarios
    ("anomalous/jammer/File/processed/chunked.jsonl", 2, "Jamming Attack (File)"),
    ("anomalous/jammer/YouTube/processed/chunked.jsonl", 2, "Jamming Attack (Video)"),
    ("anomalous/synthetic/Zone_A/File/processed/chunked.jsonl", 4, "Synthetic Fault Incident (Zone A)"),
    ("anomalous/synthetic/Zone_B/YouTube/processed/chunked.jsonl", 4, "Synthetic Fault Incident (Zone B)"),
]


def prepare_demo_samples(output_path: str = "data/demo_samples.json"):
    demo_samples: List[Dict[str, Any]] = []

    logger.info("Extracting curated demo samples from TelecomTS...")

    for file_pattern, count, scenario_name in TARGET_FILES:
        try:
            logger.info(f"Loading {count} samples from {file_pattern}...")
            samples = load_sample_batch(data_files=file_pattern, num_samples=count)
            for idx, s in enumerate(samples):
                gt = extract_ground_truth(s)
                anom_type = gt.get("anomaly_type")
                if anom_type:
                    label_name = f"{scenario_name}: {anom_type} #{idx+1}"
                else:
                    label_name = f"{scenario_name} #{idx+1}"
                # Store sample metadata with user-friendly label
                sample_entry = {
                    "scenario_name": label_name,
                    "file_pattern": file_pattern,
                    "ground_truth": gt,
                    "sample": s,
                }
                demo_samples.append(sample_entry)
        except Exception as e:
            logger.warning(f"Failed to load from {file_pattern}: {e}")

    logger.info(f"Successfully collected {len(demo_samples)} demo samples.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(demo_samples, f, indent=2)

    logger.info(f"Demo samples successfully written to {output_path}")


if __name__ == "__main__":
    prepare_demo_samples()
