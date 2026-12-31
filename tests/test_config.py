from __future__ import annotations

import pytest

from llm_judge.config import Settings, get_settings
from llm_judge.exceptions import ConfigurationError


def test_require_api_key_raises_when_missing():
    settings = Settings(_env_file=None, groq_api_key=None)
    with pytest.raises(ConfigurationError):
        settings.require_api_key()


def test_require_api_key_returns_value():
    settings = Settings(_env_file=None, groq_api_key="abc123")
    assert settings.require_api_key() == "abc123"


def test_log_level_is_uppercased():
    settings = Settings(_env_file=None, log_level="debug")
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize(
    ("value", "log_format"),
    [
        ("json", "json"),
        ("JSON", "json"),
        (" json ", "json"),
        ("text", "text"),
        ("", "text"),
        # The name has no prefix, so it may be there for another program.
        ("console", "text"),
        ("%(asctime)s %(message)s", "text"),
    ],
)
def test_a_log_format_that_is_not_json_is_the_text_format(monkeypatch, value, log_format):
    monkeypatch.setenv("LOG_FORMAT", value)
    assert Settings(_env_file=None).log_format == log_format


def test_get_settings_is_cached():
    assert get_settings() is get_settings()


def test_reads_from_environment(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "some-other-model")
    settings = Settings(_env_file=None)
    assert settings.groq_model == "some-other-model"


def test_only_the_documented_names_are_read_from_the_environment(monkeypatch):
    plain = Settings(_env_file=None).model_dump()
    for name, field in Settings.model_fields.items():
        if name.upper() != field.alias:  # GROQ_API_KEY and LOG_LEVEL are the documented names
            monkeypatch.setenv(name.upper(), "1")

    assert Settings(_env_file=None).model_dump() == plain


def test_the_key_of_another_tool_is_not_taken_for_the_judges(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-of-another-tool")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("JUDGE_OPENAI_BASE_URL", "http://localhost:8080/v1")

    settings = Settings(_env_file=None)

    assert settings.openai_api_key is None
    assert settings.openai_base_url == "http://localhost:8080/v1"


def test_an_env_file_is_read_by_the_same_names(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=sk-of-another-tool\nTEMPERATURE=0.9\nJUDGE_OPENAI_API_KEY=judge-token\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.openai_api_key == "judge-token"
    assert settings.temperature == 0.0


def test_a_blank_database_location_is_the_default(monkeypatch):
    """SQLite opened the empty name as a private database: every run was gone on closing."""
    default = Settings.model_fields["db_path"].default
    assert Settings(_env_file=None, JUDGE_DB_PATH="").db_path == default
    monkeypatch.setenv("JUDGE_DB_PATH", "   ")
    assert Settings(_env_file=None).db_path == default
    monkeypatch.setenv("JUDGE_DB_PATH", "runs.db")
    assert Settings(_env_file=None).db_path == "runs.db"
