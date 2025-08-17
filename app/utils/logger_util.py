"""
logger_util.py: Provides a base logger configuration and a utility to fetch logger instances across the project.
"""

import logging
import sys


def set_base_logger_config(level: int = logging.INFO, fmt: str = None) -> None:
    """
    Set up the base logging configuration for the whole application.
    Args:
        level (int): Logging level (default: logging.INFO).
        fmt (str): Log format string. Uses a sensible default if None.
    Returns:
        None
    """
    if fmt is None:
        fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    logging.basicConfig(level=level, format=fmt, stream=sys.stdout, force=True)


def get_logger(name: str = None) -> logging.Logger:
    """
    Get a logger instance with the given name, using the base config if not already set.
    Args:
        name (str): Logger name (usually __name__). If None, root logger is returned.
    Returns:
        logging.Logger: Configured logger instance.
    """
    return logging.getLogger(name)
