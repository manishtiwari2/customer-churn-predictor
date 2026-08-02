"""Shared logging configuration for the customer churn project."""

import logging

from src.config import LOG_LEVEL

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def get_logger(name: str, level: int | None = None) -> logging.Logger:
    """Return a module-level logger with a consistent format.

    Safe to call on every import: a handler is attached only the first time
    a given logger name is configured, so repeated calls will not duplicate
    log lines.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.
        level: Logging level to use. Defaults to the ``LOG_LEVEL`` environment
            variable (see ``.env.example``), or ``INFO`` if unset.
    """
    if level is None:
        level = logging.getLevelNamesMapping().get(LOG_LEVEL.upper(), logging.INFO)

    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger
