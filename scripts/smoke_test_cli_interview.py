"""Run the actual interview CLI once with a bounded Groq transport."""

import io
import logging
import os
import re
import socket
import sys
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from threading import Lock, local
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import requests
from langsmith import tracing_context

import main as cli
import workflow
from infra import config, llm
from scripts.smoke_test_groq import (
    ENDPOINT, SafetyStop, blocked_http, isolate_environment, verify_tracing_disabled,
)
from scripts.smoke_test_single_service import _HEADERS, _METRICS, measure_response, totals
from scripts.smoke_test_workflow import _FIXED_ERRORS, emit

_BUDGET = 8
_SERVICE = "interview_questions"
_WORKER = "interview_preparation_agent"
_TRACING_FLAGS = {
    "LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2",
}
_CLI_ERRORS = {
    "Environment configuration could not be loaded.", "Sample case file was not found.",
    "Sample case is not valid JSON.", "Sample case could not be read.",
    "Sample case does not match the request schema.", "Application configuration is invalid.",
    "Disable LangSmith tracing before running this CLI.", "Groq credentials are required.",
    "Provider initialization failed.", "interview_questions: Target role or target job title is required.",
}


def isolate():
    isolate_environment()
    os.environ.pop("HOSTED_LANGSERVE_PROJECT_NAME", None)
    for key in tuple(os.environ):
        if key.upper().startswith(("LANGSMITH_", "LANGCHAIN_")):
            del os.environ[key]
    for key in _TRACING_FLAGS:
        os.environ[key] = "false"


def cli_fields(text):
    counts = {}
    for label in ("Interview questions", "Jobs", "Job matches", "Trace events"):
        match = re.search(rf"^{label}: ([0-9]+)$", text, re.MULTILINE)
        counts[label.lower().replace(" ", "_")] = int(match[1]) if match else None
    services = [_SERVICE] if f"Requested services: {_SERVICE}" in text.splitlines() else None
    return {"requested_services": services, **counts}


def main():
    logging.disable(logging.CRITICAL)
    rows = []
    lock = Lock()
    network = local()
    stage = "unknown"
    fetch_calls = workflow_calls = 0
    settings_seen = verified_model = exit_code = reason = None
    safety_stop = False
    captured_out, captured_err = io.StringIO(), io.StringIO()
    stdout = sys.stdout
    get_settings = config.get_settings
    factory = llm.get_groq_llm
    graph_factory = workflow.build_career_graph
    synthesize = workflow.synthesize_career_draft
    run_career = workflow.run_career
    original_send = httpx.Client.send
    resolve = socket.getaddrinfo
    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex

    def publish(event, **fields):
        with redirect_stdout(stdout):
            emit(event, **fields)

    def checked_settings(*, load_dotenv_file):
        nonlocal settings_seen
        # Remove overrides that the CLI's dotenv load may have introduced.
        isolate()
        if load_dotenv_file is not False or os.environ.get("MAX_RETRIES") != "0":
            raise SafetyStop("Unexpected settings source or retry environment.")
        settings = get_settings(load_dotenv_file=load_dotenv_file)
        if settings.max_retries != 0 or settings.langsmith_tracing:
            raise SafetyStop("Unsafe effective settings.")
        settings_seen = settings
        return settings

    def checked_factory(settings):
        nonlocal verified_model
        verify_tracing_disabled()
        isolated = all(
            key in _TRACING_FLAGS | {"LANGCHAIN_HANDLER"} and value == "false"
            for key, value in os.environ.items() if key.upper().startswith(("LANGSMITH_", "LANGCHAIN_"))
        ) and all(os.environ.get(key) == "false" for key in _TRACING_FLAGS)
        key_present = bool(settings.groq_api_key and settings.groq_api_key.get_secret_value().strip())
        model_name = (settings.groq_model or "").strip()
        if settings is not settings_seen or not isolated or not key_present or not model_name:
            raise SafetyStop("Provider safety preflight could not be verified.")
        model = factory(settings)
        if model.max_retries != 0 or model.model_name != model_name:
            raise SafetyStop("Unexpected effective provider configuration.")
        verified_model = model
        publish("preflight", model=model_name, groq_key_present=key_present, tracing_disabled=True,
                max_retries=model.max_retries, request_budget=_BUDGET,
                environment_isolated=isolated, waited_seconds=round(waited, 3))
        return model

    @contextmanager
    def within_stage(label):
        nonlocal stage
        with lock:
            previous, stage = stage, label
        try:
            yield
        finally:
            with lock:
                stage = previous

    def monitored_graph(model, workers, *, output_mode):
        if workers != [_WORKER] or output_mode != "full_history":
            raise SafetyStop("Unexpected graph configuration.")
        graph = graph_factory(model, workers, output_mode=output_mode)

        def invoke(inputs, *, config):
            with within_stage("graph"):
                return graph.invoke(inputs, config=config)

        return SimpleNamespace(invoke=invoke)

    def monitored_synthesis(model, request, messages):
        with within_stage("synthesis"):
            return synthesize(model, request, messages)

    def monitored_workflow(request, model, settings):
        nonlocal workflow_calls
        workflow_calls += 1
        if (workflow_calls != 1 or request.services != [_SERVICE]
                or model is not verified_model or settings is not settings_seen):
            raise SafetyStop("Unexpected CLI workflow invocation.")
        return run_career(request, model, settings)

    def block_search(*args, **kwargs):
        nonlocal fetch_calls
        fetch_calls += 1
        raise SafetyStop("Unexpected job search invocation.")

    def guard_socket(operation):
        def guarded(*args, **kwargs):
            if not getattr(network, "allowed", False):
                raise SafetyStop("Unexpected socket path blocked.")
            return operation(*args, **kwargs)

        return guarded

    def guarded_send(client, outgoing, **kwargs):
        verify_tracing_disabled()
        if outgoing.url != ENDPOINT or outgoing.method != "POST":
            raise SafetyStop("Unexpected HTTP destination or method.")
        if verified_model is None or verified_model.max_retries != 0 or workflow_calls != 1:
            raise SafetyStop("HTTP transmission failed preflight.")
        with lock:
            if len(rows) >= _BUDGET:
                raise SafetyStop("Inference request budget exhausted.")
            row = {"request_index": len(rows) + 1, "stage": stage,
                   **dict.fromkeys(("http_status", *_METRICS, *_HEADERS, "provider_diagnostic"))}
            rows.append(row)
        kwargs["follow_redirects"] = False
        try:
            network.allowed = True
            try:
                response = original_send(direct, outgoing, **kwargs)
                response.read()
            finally:
                network.allowed = False
            measure_response(response, row)
            if not response.is_success and response.status_code != 400:
                raise SafetyStop("Groq rate-limited the request." if response.status_code == 429
                                 else "Groq returned an unsuccessful HTTP status.")
            return response
        except httpx.RequestError:
            raise SafetyStop("Groq network request failed.") from None
        finally:
            publish("request", **{key: value for key, value in row.items()
                                 if key != "visible_content_chars"})

    isolate()
    os.environ["MAX_RETRIES"] = "0"
    config.get_settings.cache_clear()
    before = perf_counter()
    sleep(60)
    waited = perf_counter() - before
    started = perf_counter()
    try:
        with (
            httpx.Client(trust_env=False, follow_redirects=False, timeout=30.0,
                         transport=httpx.HTTPTransport(trust_env=False, retries=0)) as direct,
            tracing_context(enabled=False, parent=False),
            patch.object(config, "get_settings", checked_settings),
            patch.object(llm, "get_groq_llm", checked_factory),
            patch.object(workflow, "build_career_graph", monitored_graph),
            patch.object(workflow, "synthesize_career_draft", monitored_synthesis),
            patch.object(workflow, "run_career", monitored_workflow),
            patch.object(workflow, "fetch_jobs", block_search),
            patch.object(httpx.Client, "send", guarded_send),
            patch.object(httpx.AsyncClient, "send", blocked_http),
            patch.object(requests.sessions.Session, "send", blocked_http),
            patch.object(socket, "getaddrinfo", guard_socket(resolve)),
            patch.object(socket.socket, "connect", guard_socket(connect)),
            patch.object(socket.socket, "connect_ex", guard_socket(connect_ex)),
            redirect_stdout(captured_out),
            redirect_stderr(captured_err),
        ):
            exit_code = cli.main(["--case", "interview_questions"])
            verify_tracing_disabled()
            if verified_model is not None and verified_model.max_retries != 0:
                raise SafetyStop("Retry safety changed during execution.")
    except SafetyStop as exc:
        safety_stop, reason = True, exc.args[0]
    except Exception:
        reason = "Unexpected CLI smoke test failure."
    finally:
        get_settings.cache_clear()

    elapsed = perf_counter() - started
    output = captured_out.getvalue()
    fields = cli_fields(output)
    errors = [line for line in output.splitlines() if line in _FIXED_ERRORS]
    input_errors = [line for line in captured_err.getvalue().splitlines() if line in _CLI_ERRORS]
    counts = totals(rows)
    passed = (
        exit_code == 0 and bool(fields["interview_questions"]) and not errors and not reason
        and workflow_calls == 1 and fetch_calls == 0 and 0 < len(rows) <= _BUDGET
        and verified_model is not None and verified_model.max_retries == 0
        and all(row["http_status"] == 200 for row in rows)
    )
    publish(
        "summary", cli_exit_code=exit_code, total_requests=len(rows),
        total_prompt_tokens=counts["prompt_tokens"], total_completion_tokens=counts["completion_tokens"],
        total_known_tokens=counts["known"]["total_tokens"],
        total_known_reasoning_tokens=counts["known"]["reasoning_tokens"],
        usage_complete=counts["usage_complete"], reasoning_complete=counts["reasoning_complete"],
        elapsed_seconds=round(elapsed, 3),
        minimum_remaining_tokens=min(
            (row[_HEADERS[3]] for row in rows if row[_HEADERS[3]] is not None), default=None,
        ),
        **fields, errors=errors, cli_errors=input_errors, safety_stop=safety_stop, stop_reason=reason,
        jsearch_requests=0, langsmith_requests=0, fetch_jobs_calls=fetch_calls,
        workflow_calls=workflow_calls, outcome="PASS" if passed else "FAIL",
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
