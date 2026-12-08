"""Logging setup: operational console logs and JSON security audit lines."""

from __future__ import annotations

import logging

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
AUDIT_LOGGER_NAME = "src.security.audit"


def setup_logging(log_level: str = "INFO") -> None:
    """Configure operational logging and a dedicated JSON audit logger."""
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(log_level)

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(LOG_FORMAT))
    root.addHandler(console)

    audit_logger = logging.getLogger(AUDIT_LOGGER_NAME)
    audit_logger.handlers.clear()
    audit_logger.setLevel(logging.INFO)
    audit_logger.propagate = False
    audit_handler = logging.StreamHandler()
    # Message is already a JSON string from audit.py; keep the payload intact.
    audit_handler.setFormatter(logging.Formatter("%(message)s"))
    audit_logger.addHandler(audit_handler)