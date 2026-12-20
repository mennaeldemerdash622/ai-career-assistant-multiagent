import os
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from infra import config
from infra.config import PROJECT_ROOT, Settings, get_settings


@pytest.fixture(autouse=True)
def isolate_settings_environment(monkeypatch):
    field_names = {name.casefold() for name in Settings.model_fields}
    for key in tuple(os.environ):
        if key.casefold() in field_names:
            monkeypatch.delenv(key)


def test_default_settings():
    settings = Settings(_env_file=None)

    assert settings.groq_api_key is None
    assert settings.groq_model is None
    assert settings.jsearch_api_key is None
    assert settings.temperature == 0.0
    assert settings.max_retries == 2
    assert settings.max_agent_steps == 12
    assert settings.langsmith_tracing is False
    assert settings.langsmith_api_key is None
    assert settings.langsmith_project == "ai-career-assistant"
    assert settings.app_env == "local"
    assert PROJECT_ROOT == Path(__file__).resolve().parents[1]


def test_environment_variables_are_parsed(monkeypatch):
    for key, value in {
        "GROQ_API_KEY": "synthetic-groq",
        "GROQ_MODEL": "synthetic-model",
        "JSEARCH_API_KEY": "synthetic-search",
        "TEMPERATURE": "0.2",
        "MAX_RETRIES": "3",
        "MAX_AGENT_STEPS": "16",
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "synthetic-tracing",
        "LANGSMITH_PROJECT": "offline-test",
        "APP_ENV": "production",
    }.items():
        monkeypatch.setenv(key, value)

    settings = Settings(_env_file=None)

    assert settings.groq_model == "synthetic-model"
    assert settings.temperature == 0.2
    assert settings.max_retries == 3
    assert settings.max_agent_steps == 16
    assert settings.langsmith_tracing is True
    assert settings.langsmith_project == "offline-test"
    assert settings.app_env == "production"
    for secret in (settings.groq_api_key, settings.jsearch_api_key, settings.langsmith_api_key):
        assert isinstance(secret, SecretStr)


def test_dotenv_loading_precedence_and_empty_values(monkeypatch, tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "GROQ_MODEL=dotenv-model\nTEMPERATURE=0.4\n"
        "UNRELATED_CONFIG_TEST_SETTING=ignored\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEMPERATURE", "0.8")

    settings = Settings(_env_file=dotenv)

    assert settings.groq_model == "dotenv-model"
    assert settings.temperature == 0.8
    assert "unrelated_config_test_setting" not in settings.model_dump()
    assert "GROQ_MODEL" not in os.environ

    dotenv.write_text(
        "GROQ_API_KEY=\nGROQ_MODEL=\nJSEARCH_API_KEY=\nLANGSMITH_API_KEY=\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=dotenv)
    assert settings.groq_model == ""
    for secret in (settings.groq_api_key, settings.jsearch_api_key, settings.langsmith_api_key):
        assert isinstance(secret, SecretStr)
        assert secret.get_secret_value() == ""
    assert not {"GROQ_API_KEY", "GROQ_MODEL", "JSEARCH_API_KEY", "LANGSMITH_API_KEY"} & os.environ.keys()


def test_rejects_invalid_configuration():
    for field, value in (
        ("temperature", -0.1),
        ("temperature", 2.1),
        ("max_retries", -1),
        ("max_agent_steps", 0),
        ("app_env", "staging"),
    ):
        with pytest.raises(ValidationError) as error:
            Settings(_env_file=None, **{field: value})
        assert error.value.errors()[0]["loc"] == (field,)


def test_secret_representations_are_masked():
    values = {
        "groq_api_key": "synthetic-groq-secret",
        "jsearch_api_key": "synthetic-search-secret",
        "langsmith_api_key": "synthetic-tracing-secret",
    }
    settings = Settings(_env_file=None, **values)

    for field, value in values.items():
        secret = getattr(settings, field)
        assert isinstance(secret, SecretStr)
        assert secret.get_secret_value() == value
        assert value not in str(settings)
        assert value not in repr(settings)


def test_settings_are_cached_until_explicitly_cleared(monkeypatch):
    calls = []

    def create_isolated_settings():
        settings = Settings(_env_file=None)
        calls.append(settings)
        return settings

    monkeypatch.setattr(config, "Settings", create_isolated_settings)
    get_settings.cache_clear()
    try:
        assert calls == []
        first = get_settings()
        assert get_settings() is first
        assert len(calls) == 1

        monkeypatch.setenv("MAX_RETRIES", "5")
        assert get_settings() is first
        assert first.max_retries == 2
        assert len(calls) == 1

        get_settings.cache_clear()
        refreshed = get_settings()
        assert refreshed is not first
        assert refreshed.max_retries == 5
        assert len(calls) == 2
    finally:
        get_settings.cache_clear()


def test_get_settings_default_mode_loads_the_configured_dotenv(monkeypatch, tmp_path):
    path = tmp_path / ".env"
    path.write_text("GROQ_MODEL=synthetic-file-model\n", encoding="utf-8")
    monkeypatch.setitem(Settings.model_config, "env_file", path)
    get_settings.cache_clear()
    try:
        default = get_settings()
        assert default.groq_model == "synthetic-file-model"
        assert get_settings(load_dotenv_file=True) is default
    finally:
        get_settings.cache_clear()


def test_get_settings_without_dotenv_uses_a_separate_cache_entry(monkeypatch, tmp_path):
    path = tmp_path / ".env"
    path.write_text("GROQ_MODEL=synthetic-file-model\n", encoding="utf-8")
    monkeypatch.setitem(Settings.model_config, "env_file", path)
    get_settings.cache_clear()
    try:
        without_file = get_settings(load_dotenv_file=False)
        with_file = get_settings()
        assert without_file.groq_model is None
        assert with_file.groq_model == "synthetic-file-model"
        assert get_settings(load_dotenv_file=False) is without_file
        assert get_settings() is with_file
    finally:
        get_settings.cache_clear()


def test_cli_dotenv_loading_keeps_existing_environment_value(monkeypatch, tmp_path):
    from dotenv import load_dotenv

    path = tmp_path / ".env"
    path.write_text("GROQ_MODEL=synthetic-file-model\n", encoding="utf-8")
    monkeypatch.setenv("GROQ_MODEL", "synthetic-environment-model")
    monkeypatch.setitem(Settings.model_config, "env_file", path)
    get_settings.cache_clear()
    try:
        load_dotenv(dotenv_path=path, override=False)

        assert os.environ["GROQ_MODEL"] == "synthetic-environment-model"
        assert get_settings(load_dotenv_file=False).groq_model == "synthetic-environment-model"
    finally:
        get_settings.cache_clear()
