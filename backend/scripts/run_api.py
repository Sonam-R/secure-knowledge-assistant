"""Run the REST API (uvicorn)."""

import os

import uvicorn

from src.api.app import create_app
from src.config import load_settings


def main() -> None:
    os.environ.setdefault("APP_ENV", "development")
    settings = load_settings()
    app = create_app(settings)
    uvicorn.run(app, host=settings.api_host, port=settings.api_port, log_level=settings.log_level.lower())


if __name__ == "__main__":
    main()