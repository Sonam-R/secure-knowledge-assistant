"""Basic logging setup shared by the whole application."""

import logging

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(log_level: str = "INFO") -> None:
    """Send logs to the console at the given level (e.g. 'INFO', 'DEBUG').

    Call once at startup. Modules then use `logging.getLogger(__name__)`.
    """
    logging.basicConfig(level=log_level, format=LOG_FORMAT, force=True)
