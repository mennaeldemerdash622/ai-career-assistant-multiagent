"""Construct the application's Groq chat model."""

import os

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq

from infra.config import Settings, get_settings


def get_groq_llm(
    settings: Settings | None = None,
) -> BaseChatModel:
    """Validate required Groq settings and construct a chat model locally.

    Settings permits missing and blank values. This factory rejects them before
    construction. The installed ChatGroq constructor makes no network call.
    Account authentication and model availability are verified separately.
    """
    settings = settings if settings is not None else get_settings()

    if settings.groq_api_key is None:
        raise ValueError("Groq API key is required.")

    api_key = settings.groq_api_key.get_secret_value().strip()
    if not api_key:
        raise ValueError("Groq API key is required.")

    if not settings.groq_model or not settings.groq_model.strip():
        raise ValueError("Groq model is required.")

    return ChatGroq(
        api_key=api_key,
        model=settings.groq_model.strip(),
        temperature=settings.temperature,
        max_retries=settings.max_retries,
    )


def configure_langsmith(settings: Settings | None = None) -> None:
    """Set tracing environment defaults before the first tracing lookup.

    Cached lookups and existing tracing clients may retain earlier values.
    Environment values are strings, and an exported key is plaintext accessible
    to same-process code and normally inherited by child processes. Explicit
    tracing contexts and callbacks can override environment defaults.
    """
    settings = settings if settings is not None else get_settings()
    flags = (
        "LANGSMITH_TRACING",
        "LANGSMITH_TRACING_V2",
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_TRACING",
    )
    enabled = "true" if settings.langsmith_tracing else "false"
    updates = dict.fromkeys(flags, enabled)
    updates["LANGCHAIN_HANDLER"] = "false"

    if settings.langsmith_tracing:
        secret = settings.langsmith_api_key
        api_key = secret.get_secret_value().strip() if secret is not None else ""
        if not api_key:
            raise ValueError("LangSmith API key is required.")
        if "\x00" in api_key:
            raise ValueError("LangSmith API key is invalid.")

        project = settings.langsmith_project.strip()
        hosted_project = os.environ.get("HOSTED_LANGSERVE_PROJECT_NAME")
        if not project or "\x00" in project or hosted_project not in (None, project):
            raise ValueError("LangSmith project configuration is invalid.")

        updates["LANGSMITH_API_KEY"] = api_key
        updates["LANGSMITH_PROJECT"] = project

    os.environ.update(updates)
