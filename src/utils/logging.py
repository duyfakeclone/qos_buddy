"""Logging utilities for QoS Buddy."""

import logging
import sys
from typing import Optional


def get_logger(name: str = "qos_buddy", level: int = logging.INFO) -> logging.Logger:
    """Get or configure a standard logger.

    Args:
        name: Name of the logger.
        level: Logging level (default INFO).

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger
