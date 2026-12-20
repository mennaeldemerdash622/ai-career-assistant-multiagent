import os
import socket
import subprocess
import sys

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq

from infra import llm
from infra.config import Settings
from infra.llm import get_groq_llm
from infra.llm import configure_langsmith


@pytest.fixture(autouse=True)
def isolate_environment_and_network(monkeypatch):
    field_names = {name.casefold() for name in Settings.model_fields}
    proxy_names = {"http_proxy", "https_proxy", "all_proxy", "no_proxy", "ssl_cert_file", "ssl_cert_dir"}
    for key in tuple(os.environ):
        name = key.casefold()
        if name in field_names or name in proxy_names or name == "hosted_langserve_project_name" or name.startswith(("groq_", "langsmith_", "langchain_")):
            monkeypatch.delenv(key)
    for key in (*TRACING_FLAGS, "LANGCHAIN_HANDLER", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)

    def block_network(*args, **kwargs):
        pytest.fail("Network access is forbidden in LLM factory tests.")

    monkeypatch.setattr(socket, "getaddrinfo", block_network)
    monkeypatch.setattr(socket, "create_connection", block_network)
    monkeypatch.setattr(socket.socket, "connect", block_network)
    monkeypatch.setattr(socket.socket, "connect_ex", block_network)


def test_constructs_chat_groq_from_valid_settings():
    key = "synthetic-factory-key"
    settings = Settings(
        _env_file=None,
        groq_api_key=key,
        groq_model="synthetic-model",
        temperature=0.35,
        max_retries=4,
    )

    model = get_groq_llm(settings)

    assert isinstance(model, BaseChatModel)
    assert isinstance(model, ChatGroq)
    assert model.model_name == "synthetic-model"
    assert model.temperature == 0.35
    assert model.max_retries == 4
    assert key not in str(model)
    assert key not in repr(model)


def test_rejects_missing_or_blank_api_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-environment-key")
    for key in (None, "", " \t "):
        settings = Settings(_env_file=None, groq_api_key=key, groq_model="synthetic-model")
        with pytest.raises(ValueError) as error:
            get_groq_llm(settings)
        assert str(error.value) == "Groq API key is required."


def test_rejects_missing_or_blank_model_name():
    for model_name in (None, "", " \t "):
        settings = Settings(_env_file=None, groq_api_key="synthetic-key", groq_model=model_name)
        with pytest.raises(ValueError) as error:
            get_groq_llm(settings)
        assert str(error.value) == "Groq model is required."


def test_resolves_default_settings_and_strips_whitespace(monkeypatch):
    key = "synthetic-padded-key"
    settings = Settings(
        _env_file=None,
        groq_api_key=f" {key} ",
        groq_model=" synthetic-padded-model ",
        temperature=0.15,
        max_retries=3,
    )
    calls = []

    def get_isolated_settings():
        calls.append(True)
        return settings

    monkeypatch.setattr(llm, "get_settings", get_isolated_settings)
    model = get_groq_llm()

    assert calls == [True]
    assert model.model_name == "synthetic-padded-model"
    assert model.groq_api_key.get_secret_value() == key
    assert model.temperature == 0.15
    assert model.max_retries == 3


def test_does_not_change_environment():
    settings = Settings(
        _env_file=None, groq_api_key="synthetic-key", groq_model="synthetic-model",
    )
    before = os.environ.copy()
    get_groq_llm(settings)
    after = os.environ.copy()

    if before != after:
        pytest.fail("LLM factory changed the process environment.")


TRACING_FLAGS = (
    "LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING",
)


def test_langsmith_tracing_is_disabled_by_default():
    configure_langsmith(Settings(_env_file=None))

    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert "LANGSMITH_API_KEY" not in os.environ
    assert "LANGSMITH_PROJECT" not in os.environ


def test_langsmith_explicitly_disables_existing_tracing_flags(monkeypatch):
    for flag in (*TRACING_FLAGS, "LANGCHAIN_HANDLER"):
        monkeypatch.setenv(flag, "true")

    configure_langsmith(Settings(_env_file=None, langsmith_tracing=False))

    assert all(os.environ[flag] == "false" for flag in (*TRACING_FLAGS, "LANGCHAIN_HANDLER"))


def test_disabled_langsmith_preserves_key_and_project_environment(monkeypatch):
    existing = {
        "LANGSMITH_API_KEY": "synthetic-modern-key",
        "LANGCHAIN_API_KEY": "synthetic-legacy-key",
        "LANGSMITH_PROJECT": "synthetic-modern-project",
        "LANGCHAIN_PROJECT": "synthetic-legacy-project",
        "LANGCHAIN_SESSION": "synthetic-session",
        "HOSTED_LANGSERVE_PROJECT_NAME": "synthetic-hosted-project",
    }
    for name, value in existing.items():
        monkeypatch.setenv(name, value)

    configure_langsmith(Settings(_env_file=None, langsmith_tracing=False))

    assert all(os.environ[name] == value for name, value in existing.items())


def test_enables_langsmith_with_configured_key_and_project(monkeypatch):
    for flag in TRACING_FLAGS:
        monkeypatch.setenv(flag, "false")
    configure_langsmith(Settings(
        _env_file=None, langsmith_tracing=True,
        langsmith_api_key=" synthetic-key ", langsmith_project=" synthetic-project ",
    ))

    assert all(os.environ[flag] == "true" for flag in TRACING_FLAGS)
    assert os.environ["LANGCHAIN_HANDLER"] == "false"
    assert os.environ["LANGSMITH_API_KEY"] == "synthetic-key"
    assert os.environ["LANGSMITH_PROJECT"] == "synthetic-project"


def test_langsmith_startup_configuration_controls_effective_tracing():
    for enabled in ("false", "true"):
        environment = {
            **{key: os.environ[key] for key in ("SYSTEMROOT", "PATH") if key in os.environ},
            "LANGCHAIN_TRACING_V2": "false" if enabled == "true" else "true",
            "LANGCHAIN_API_KEY": "synthetic-legacy-key",
            "LANGCHAIN_PROJECT": "synthetic-legacy-project",
        }
        subprocess.run(
            [sys.executable, "-B", "-c", """
import socket
import sys

def block_network(*args, **kwargs):
    raise AssertionError("Network access is forbidden.")

socket.getaddrinfo = socket.create_connection = block_network
socket.socket.connect = socket.socket.connect_ex = block_network

from infra.config import Settings
from infra.llm import configure_langsmith
from langsmith.utils import get_api_key, get_tracer_project, tracing_is_enabled

enabled = sys.argv[1] == "true"
configure_langsmith(Settings(
    _env_file=None, langsmith_tracing=enabled,
    langsmith_api_key="synthetic-key", langsmith_project="synthetic-project",
))
assert tracing_is_enabled() is enabled
if enabled:
    assert get_api_key(None) == "synthetic-key"
    assert get_tracer_project() == "synthetic-project"
else:
    from langchain_core.callbacks import CallbackManager
    from langchain_core.tracers.langchain import LangChainTracer
    assert not any(isinstance(handler, LangChainTracer) for handler in CallbackManager.configure().handlers)
""", enabled],
            env=environment,
            check=True,
            timeout=30,
        )


def test_invalid_langsmith_settings_leave_environment_unchanged(monkeypatch):
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("HOSTED_LANGSERVE_PROJECT_NAME", "synthetic-hosted")
    cases = (
        (None, "synthetic-project", "LangSmith API key is required."),
        ("", "synthetic-project", "LangSmith API key is required."),
        (" \t ", "synthetic-project", "LangSmith API key is required."),
        ("synthetic\x00key", "synthetic-project", "LangSmith API key is invalid."),
        ("synthetic-key", " ", "LangSmith project configuration is invalid."),
        ("synthetic-key", "synthetic-project", "LangSmith project configuration is invalid."),
    )
    for key, project, message in cases:
        settings = Settings(
            _env_file=None, langsmith_tracing=True, langsmith_api_key=key, langsmith_project=project,
        )
        before = dict(os.environ)
        with pytest.raises(ValueError) as error:
            configure_langsmith(settings)
        assert dict(os.environ) == before
        assert str(error.value) == message
        assert "synthetic" not in str(error.value)


def test_langsmith_resolves_default_settings(monkeypatch):
    calls = []

    def get_isolated_settings():
        calls.append(True)
        return Settings(_env_file=None)

    monkeypatch.setattr(llm, "get_settings", get_isolated_settings)
    configure_langsmith()

    assert calls == [True]
    assert os.environ["LANGSMITH_TRACING"] == "false"
