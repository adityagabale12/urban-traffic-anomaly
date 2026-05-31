"""
src/utils/logger.py
===================
Centralized logging configuration using Loguru.
Provides both console and rotating file logging.
"""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger


def setup_logger(
    log_dir: Optional[str] = None,
    level: str = "INFO",
    rotation: str = "10 MB",
    retention: str = "7 days",
    log_format: str = (
        "{time:YYYY-MM-DD HH:mm:ss} | "
        "<level>{level:<8}</level> | "
        "{name}:{function}:{line} | "
        "{message}"
    ),
) -> None:
    """
    Configure Loguru for console + file logging.

    Args:
        log_dir:   Directory for log files. If None, file logging is skipped.
        level:     Minimum log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        rotation:  When to rotate log files (e.g., "10 MB", "1 day").
        retention: How long to keep old logs (e.g., "7 days").
        log_format: Log line format string.
    """
    # Remove default Loguru handler to avoid duplicate output
    logger.remove()

    # ── Console handler ─────────────────────────────────────────────────────
    logger.add(
        sys.stdout,
        level=level,
        format=log_format,
        colorize=True,
        backtrace=True,     # Show full traceback for exceptions
        diagnose=True,      # Show variable values in tracebacks
    )

    # ── File handler (rotating) ─────────────────────────────────────────────
    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_path / "pipeline_{time}.log",
            level=level,
            format=log_format,
            rotation=rotation,
            retention=retention,
            compression="zip",  # Compress rotated logs to save disk space
            backtrace=True,
            diagnose=False,     # Disable in file to avoid leaking sensitive data
        )

    logger.info("Logger initialized | level={} | file_logging={}", level, log_dir is not None)


def get_logger(name: str):
    """
    Return a named logger context (binds name to each log record).

    Args:
        name: Module or class name for context labeling.

    Returns:
        Loguru logger with bound name context.
    """
    return logger.bind(name=name)
