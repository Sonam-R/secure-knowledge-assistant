"""Application entry point. Run with:  python -m src.main"""

import logging
import sys

from pydantic import ValidationError

from src.config import Settings, load_settings
from src.logging_config import setup_logging

logger = logging.getLogger(__name__)


def run() -> Settings:
    """Load configuration, set up logging, and report that the app is ready."""
    settings = load_settings()
    setup_logging(settings.log_level)
    logger.info("%s started (env=%s)", settings.app_name, settings.app_env)
    logger.debug("Source documents folder: %s", settings.data_source_dir)
    return settings


def main() -> int:
    """Run the app and return a process exit code (0 = success)."""
    try:
        run()
    except ValidationError as error:
        # Print only setting names and problems; never print the values (they may be secrets).
        print("Invalid configuration. Copy .env.example to .env and fix:", file=sys.stderr)
        for problem in error.errors():
            name = ".".join(str(part) for part in problem["loc"])
            print(f"  - {name}: {problem['msg']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
