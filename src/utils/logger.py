"""Centralized logging factory for the RAG framework.

All modules import `get_logger(__name__)` from this module rather than
calling `logging.basicConfig(...)` independently. This gives us a single
place to control log format, level, and output handlers for the entire
framework — essential for research reproducibility and production observability.
"""

import logging
import sys
from typing import Optional


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Creates and returns a named logger with a consistent format.

    Uses a module-level check to avoid adding duplicate handlers when
    `get_logger` is called multiple times for the same name (which is the
    default Python `logging` behaviour for child loggers).

    Args:
        name (str): Logger name — callers should always pass `__name__`.
        level (int): Logging level. Defaults to INFO.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)

    # Only add handler if the logger has none yet (avoids duplicate output)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False  # Prevent double-logging via root logger

    return logger
