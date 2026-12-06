"""Initial tests: configuration loads and validates, and the app starts."""

import pytest
from pydantic import ValidationError

from src.config import PROJECT_ROOT, Settings
from src.main import main, run


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Isolate tests from the developer's real environment and .env file."""
    for name in ("APP_ENV", "APP_NAME", "LOG_LEVEL", "DATA_SOURCE_DIR"):
        monkeypatch.delenv(name, raising=False)
    # Make Settings ignore the real .env file during tests.
    monkeypatch.setitem(Settings.model_config, "env_file", None)


def test_settings_load_with_required_values(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")

    settings = Settings()

    assert settings.app_env == "development"
    assert settings.log_level == "INFO"  # default
    assert settings.data_source_dir == (PROJECT_ROOT / "data/source").resolve()


def test_missing_required_setting_fails():
    with pytest.raises(ValidationError) as error:
        Settings()

    assert error.value.errors()[0]["loc"] == ("app_env",)


def test_invalid_values_are_rejected(monkeypatch):
    monkeypatch.setenv("APP_ENV", "nonsense")

    with pytest.raises(ValidationError):
        Settings()


def test_log_level_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    assert Settings().log_level == "DEBUG"


def test_application_starts(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")

    assert run().app_env == "development"
    assert main() == 0


def test_main_returns_error_code_on_invalid_config(capsys):
    assert main() == 1
    assert "app_env" in capsys.readouterr().err
