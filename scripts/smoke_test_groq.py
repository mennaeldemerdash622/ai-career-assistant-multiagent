"""Run the opt-in Groq smoke test with a shared HTTP request budget."""

import json
import logging
import os
import re
from collections import Counter
from threading import Lock
from time import perf_counter
from unittest.mock import patch

import httpx
import requests
from langchain_core.callbacks import CallbackManager
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tracers.langchain import LangChainTracer
from langsmith import tracing_context
from langsmith.utils import tracing_is_enabled

from agents.supervisor import (
    CareerDraft,
    build_career_graph,
    extract_traces,
    format_career_prompt,
    synthesize_career_draft,
)
from core.models import CareerRequest
from infra.config import Settings, get_settings
from infra.llm import get_groq_llm


ENDPOINT = httpx.URL("https://api.groq.com/openai/v1/chat/completions")
MAX_REQUESTS = 5
WORKER = "interview_preparation_agent"
STAGES = ("handoff", "synthesis")


class SmokeFailure(Exception):
    """Carry only a fixed, public diagnostic."""


class SafetyStop(BaseException):
    """Abort immediately, including across SDK and synthesis error handlers."""


def require(condition, message):
    if not condition:
        raise SmokeFailure(message)


def visible_text(message):
    if isinstance(message.content, str):
        return message.content.strip()
    parts = []
    for block in message.content:
        text = block if isinstance(block, str) else (
            block.get("text") if block.get("type") == "text" else None
        )
        if isinstance(text, str) and text.strip():
            parts.append(text)
    return "\n".join(parts).strip()


def isolate_environment():
    overrides = {"SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"}
    for key in tuple(os.environ):
        name = key.upper()
        if name.endswith("_PROXY") or name in overrides or (
            name.startswith(("LANGSMITH_", "LANGCHAIN_", "GROQ_"))
            and name not in {"GROQ_API_KEY", "GROQ_MODEL", "LANGSMITH_TRACING"}
        ):
            os.environ.pop(key)


def verify_tracing_disabled():
    manager = CallbackManager.configure()
    if tracing_is_enabled() or any(isinstance(handler, LangChainTracer) for handler in manager.handlers):
        raise SafetyStop("Tracing is active.")


def blocked_http(*args, **kwargs):
    raise SafetyStop("Unexpected HTTP client path blocked.")


def safe_error(exc):
    if isinstance(exc, (SmokeFailure, SafetyStop)):
        return {"reason": exc.args[0]}
    status = getattr(exc, "status_code", None)
    return {"category": type(exc).__name__, "http_status": status if isinstance(status, int) else None}


def provider_diagnostic(response):
    diagnostic = {"http_status": response.status_code}
    try:
        payload = response.json()
    except (ValueError, UnicodeError):
        return diagnostic
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return diagnostic
    if error.get("code") == "tool_use_failed":
        return {**diagnostic, "code": "tool_use_failed"}
    for field in ("type", "code"):
        value = error.get(field)
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value):
            diagnostic[field] = value
    return diagnostic


def run_stages():
    isolate_environment()
    settings = get_settings()
    key_present = bool(settings.groq_api_key and settings.groq_api_key.get_secret_value().strip())
    model = (settings.groq_model or "").strip()
    require(key_present, "Groq credential is missing or blank.")
    require(bool(model), "Groq model is missing or blank.")
    require(settings.langsmith_tracing is False, "Configuration enables tracing.")
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
        os.environ[name] = "false"

    run_settings = Settings.model_validate({
        **settings.model_dump(exclude={"jsearch_api_key", "langsmith_api_key"}),
        "max_retries": 0,
    })
    print(json.dumps({"model": model, "groq_key_present": key_present, "tracing": False}))

    counts = Counter()
    usage = Counter()
    rate_limits = {}
    provider_errors = {}
    lock = Lock()
    stage = "setup"
    original_send = httpx.Client.send

    with httpx.Client(trust_env=False, follow_redirects=False, timeout=30.0) as direct:
        def guarded_send(client, request, **kwargs):
            verify_tracing_disabled()
            if request.url != ENDPOINT or request.method != "POST":
                raise SafetyStop("Non-Groq or non-inference HTTP request blocked.")
            with lock:
                if counts.total() >= MAX_REQUESTS:
                    raise SafetyStop("Inference request budget exhausted.")
                counts[stage] += 1
            kwargs["follow_redirects"] = False
            try:
                response = original_send(direct, request, **kwargs)
                response.read()
            except httpx.RequestError:
                raise SafetyStop("Groq network request failed.") from None
            for name in (
                "x-ratelimit-limit-requests", "x-ratelimit-remaining-requests",
                "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens",
            ):
                value = response.headers.get(name, "")
                if value.isascii() and value.isdecimal():
                    rate_limits[name] = int(value)
            if not response.is_success:
                provider_errors[stage] = provider_diagnostic(response)
                if response.status_code == 400:
                    return response
                raise SafetyStop("Groq returned an unsuccessful HTTP status.")
            metadata = response.json().get("usage") or {}
            for key in ("prompt_tokens", "completion_tokens"):
                value = metadata.get(key)
                if type(value) is int:
                    usage[stage, key] += value
            return response

        with (
            tracing_context(enabled=False, parent=False),
            patch.object(httpx.Client, "send", guarded_send),
            patch.object(httpx.AsyncClient, "send", blocked_http),
            patch.object(requests.sessions.Session, "send", blocked_http),
        ):
            verify_tracing_disabled()
            llm = get_groq_llm(run_settings)
            require(llm.max_retries == 0, "SDK retries are enabled.")
            request = CareerRequest(
                services=["interview_questions"], target_role="Junior AI Engineer", experience_level="entry",
            )
            messages = []
            blocked = False
            for stage in STAGES:
                if blocked or counts.total() >= MAX_REQUESTS:
                    print(json.dumps({"stage": stage, "status": "NOT RUN", "requests": 0,
                                      "reason": "Earlier stage failed or budget exhausted."}))
                    continue
                started = perf_counter()
                details = {}
                try:
                    if stage == "handoff":
                        graph = build_career_graph(llm, [WORKER], output_mode="full_history")
                        prompt = format_career_prompt(request) + "\nDelegate once and request two short questions, one per category."
                        messages = graph.invoke({"messages": [HumanMessage(content=prompt)]},
                                                config={"recursion_limit": 8})["messages"]
                        speakers = {message.name for message in messages if isinstance(message, AIMessage)}
                        calls = [message.name for message in messages if isinstance(message, ToolMessage)
                                 and message.status == "success"]
                        require(speakers == {WORKER, "career_supervisor"} and calls == [
                            f"transfer_to_{WORKER}", "transfer_back_to_career_supervisor",
                        ], "Expected exactly one authorized handoff and return.")
                        require(any(isinstance(message, AIMessage) and message.name == WORKER
                                    and not message.tool_calls and visible_text(message) for message in messages),
                                "The worker returned no visible response.")
                        require(isinstance(messages[-1], AIMessage) and messages[-1].name == "career_supervisor"
                                and not messages[-1].tool_calls, "The supervisor did not terminate after the return.")
                        details = {"speakers": sorted(speakers), "handoffs": calls,
                                   "trace": [trace.model_dump() for trace in extract_traces(messages)]}
                    else:
                        details["exception_escaped_synthesis"] = True
                        draft, errors = synthesize_career_draft(llm, request, messages)
                        details["exception_escaped_synthesis"] = False
                        if provider_errors.get(stage, {}).get("http_status") == 400:
                            empty = isinstance(draft, CareerDraft) and draft == CareerDraft()
                            expected_errors = errors == ["Result synthesis failed."]
                            details.update(
                                empty_valid_draft=empty,
                                expected_errors=expected_errors,
                                outcome="graceful_failure" if empty and expected_errors else "broken_error_handling",
                            )
                            raise SmokeFailure("Groq rejected the synthesis request.")
                        evidence = " ".join(
                            visible_text(message).casefold() for message in messages
                            if isinstance(message, AIMessage) and message.name == WORKER and not message.tool_calls
                        )
                        evidence = " ".join(evidence.split())
                        details["errors"] = errors
                        require(isinstance(draft, CareerDraft) and bool(draft.interview_questions)
                                and draft.cv_analysis is None and draft.cover_letter is None and not errors,
                                "Synthesis did not produce the supported interview-only draft.")
                        require(all(question.question.strip() and " ".join(question.question.casefold().split()) in evidence
                                    for question in draft.interview_questions),
                                "Synthesized question text could not be matched to the worker evidence.")
                        details["question_categories"] = [
                            question.category for question in draft.interview_questions
                        ]
                    status = "PASS"
                except (Exception, SafetyStop) as exc:
                    failure = safe_error(exc)
                    details.update(failure)
                    if stage in provider_errors:
                        details["provider_error"] = provider_errors[stage]
                        if stage == "synthesis" and provider_errors[stage]["http_status"] == 400:
                            details.setdefault("outcome", "broken_error_handling")
                    status, blocked = "FAIL", True
                print(json.dumps({
                    "stage": stage, "status": status, "seconds": round(perf_counter() - started, 3),
                    "requests": counts[stage], "details": details,
                    "tokens": {key: usage[stage, key] for key in ("prompt_tokens", "completion_tokens")
                               if (stage, key) in usage},
                }, ensure_ascii=False))
    print(json.dumps({
        "total_requests": counts.total(),
        "tokens": {key: sum(value for (_, amount), value in usage.items() if amount == key)
                   for key in ("prompt_tokens", "completion_tokens") if any(amount == key for _, amount in usage)},
        "rate_limit_headers": rate_limits,
    }))
    return int(blocked)


def main():
    started = perf_counter()
    logging.disable(logging.CRITICAL)
    try:
        exit_code = run_stages()
    except (Exception, SafetyStop) as exc:
        print(json.dumps({"preflight": "FAIL", **safe_error(exc)}))
        for stage in STAGES:
            print(json.dumps({"stage": stage, "status": "NOT RUN", "requests": 0}))
        exit_code = 1
    print(json.dumps({"total_seconds": round(perf_counter() - started, 3)}))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
