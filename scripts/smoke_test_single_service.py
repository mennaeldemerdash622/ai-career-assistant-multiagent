"""Measure one interview-service workflow against Groq with sanitized output."""

import logging
import os
from contextlib import contextmanager
from threading import Lock
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import requests
from langsmith import tracing_context

import workflow
from core.models import CareerRequest, CareerResult
from infra.config import Settings, get_settings
from infra.llm import get_groq_llm
from scripts.smoke_test_groq import (
    ENDPOINT, SafetyStop, SmokeFailure, blocked_http, isolate_environment,
    require, verify_tracing_disabled,
)
from scripts.smoke_test_workflow import (
    _FIXED_ERRORS, _GRAPH_ERROR, _HEADERS, _STEP_ERROR, _SYNTHESIS_ERROR, emit,
)

_MODEL = "openai/gpt-oss-120b"
_SERVICE = "interview_questions"
_WORKER = "interview_preparation_agent"
_BUDGET = 8
_WAIT_SECONDS = 60
_METRICS = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens")
_ERROR_TYPES = {"invalid_request_error", "rate_limit_error", "rate_limit_exceeded"}
_ERROR_CODES = {"tool_use_failed", "rate_limit_exceeded"}


def mapping(value):
    return value if isinstance(value, dict) else {}


def counter(value):
    return value if type(value) is int and value >= 0 else None


def share(reasoning, completion):
    if reasoning is not None and completion and reasoning <= completion:
        return round(reasoning / completion, 6)
    return None


def usage(payload):
    values = mapping(payload.get("usage"))
    return {
        **{name: counter(values.get(name)) for name in _METRICS[:3]},
        "reasoning_tokens": counter(mapping(values.get("completion_tokens_details")).get("reasoning_tokens")),
    }


def measure_response(response, row):
    row["http_status"] = response.status_code
    for header in _HEADERS:
        value = response.headers.get(header, "")
        if value.isascii() and value.isdecimal() and len(value) <= 18:
            row[header] = int(value)
    if response.status_code not in (400, 429) and not response.is_success:
        return
    try:
        payload = mapping(response.json())
    except ValueError:
        payload = {}
    if response.status_code in (400, 429):
        error = mapping(payload.get("error"))
        allowed = {"type": _ERROR_TYPES, "code": _ERROR_CODES}
        row["provider_diagnostic"] = {
            "http_status": response.status_code,
            **{name: value if isinstance(value := error.get(name), str) and value in known else None
               for name, known in allowed.items()},
        }
        return
    row.update(usage(payload))
    row["reasoning_share"] = share(row["reasoning_tokens"], row["completion_tokens"])
    choices = payload.get("choices")
    if isinstance(choices, list):
        lengths = [
            len(content) for choice in choices
            if isinstance(content := mapping(mapping(choice).get("message")).get("content"), str)
        ]
        row["visible_content_chars"] = sum(lengths) if lengths else None


def totals(rows):
    known = {}
    complete = {}
    for name in _METRICS:
        values = [row[name] for row in rows if row[name] is not None]
        known[name] = sum(values) if values else None
        complete[name] = bool(rows) and len(values) == len(rows)
    return {
        "requests": len(rows),
        **{name: known[name] if complete[name] else None for name in _METRICS},
        "known": known,
        "usage_complete": all(complete[name] for name in _METRICS[:3]),
        "reasoning_complete": complete["reasoning_tokens"],
        "reasoning_share": share(known["reasoning_tokens"], known["completion_tokens"])
        if complete["reasoning_tokens"] and complete["completion_tokens"] else None,
    }


def summarize_result(result):
    if result is None:
        return dict.fromkeys((
            "interview_questions", "technical_questions", "behavioral_questions", "cv_analysis",
            "cover_letter", "jobs", "job_matches", "trace_events", "errors",
            "step_limit_reached", "graph_failed", "synthesis_failed", "outputs_complete",
        ))
    questions = result.interview_questions
    return {
        "interview_questions": len(questions),
        "technical_questions": sum(q.category == "technical" for q in questions),
        "behavioral_questions": sum(q.category == "behavioral" for q in questions),
        "cv_analysis": result.cv_analysis is not None, "cover_letter": result.cover_letter is not None,
        "jobs": len(result.jobs), "job_matches": len(result.job_matches), "trace_events": len(result.trace),
        "errors": [error if error in _FIXED_ERRORS else "Unexpected workflow error." for error in result.errors],
        "step_limit_reached": _STEP_ERROR in result.errors,
        "graph_failed": _GRAPH_ERROR in result.errors,
        "synthesis_failed": _SYNTHESIS_ERROR in result.errors,
        "outputs_complete": (
            bool(questions) and all(q.question.strip() and q.category in {"technical", "behavioral"}
                                    for q in questions)
            and result.cv_analysis is None and result.cover_letter is None
            and not result.jobs and not result.job_matches and bool(result.trace)
        ),
    }


def main():
    logging.disable(logging.CRITICAL)
    lock = Lock()
    rows = []
    stage = "unknown"
    fetch_calls = checked = mismatched = 0
    started = elapsed = waited = result = reason = None
    budget_blocked = safety_stop = False
    original_send = httpx.Client.send
    build_graph = workflow.build_career_graph
    synthesize = workflow.synthesize_career_draft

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

    def monitored_graph(llm, workers, *, output_mode):
        if workers != [_WORKER] or output_mode != "full_history":
            raise SafetyStop("Unexpected worker or graph configuration.")
        graph = build_graph(llm, workers, output_mode=output_mode)

        def invoke(inputs, *, config):
            if config.get("recursion_limit") != 12:
                raise SafetyStop("Unexpected graph recursion limit.")
            with within_stage("graph"):
                return graph.invoke(inputs, config=config)

        return SimpleNamespace(invoke=invoke)

    def monitored_synthesis(llm, request, messages):
        if request.services != [_SERVICE]:
            raise SafetyStop("Unexpected synthesis services.")
        with within_stage("synthesis"):
            return synthesize(llm, request, messages)

    def block_search(*args, **kwargs):
        nonlocal fetch_calls
        with lock:
            fetch_calls += 1
        raise SafetyStop("Unexpected job search invocation.")

    def guarded_send(client, request, **kwargs):
        nonlocal budget_blocked
        verify_tracing_disabled()
        if started is None or request.url != ENDPOINT or request.method != "POST":
            raise SafetyStop("Unexpected HTTP destination, method or execution phase.")
        with lock:
            if len(rows) >= _BUDGET:
                budget_blocked = True
                raise SafetyStop("Inference request budget exhausted.")
            row = {
                "request_index": len(rows) + 1, "stage": stage,
                **dict.fromkeys(("http_status", *_METRICS, "reasoning_share", "visible_content_chars",
                                 *_HEADERS, "provider_diagnostic", "network_failure")),
            }
            rows.append(row)
        kwargs["follow_redirects"] = False
        try:
            response = original_send(direct, request, **kwargs)
            row["http_status"] = response.status_code
            response.read()
            measure_response(response, row)
            if not response.is_success and response.status_code != 400:
                raise SafetyStop("Groq rate-limited the request." if response.status_code == 429
                                 else "Groq returned an unsuccessful HTTP status.")
            return response
        except httpx.RequestError:
            row["network_failure"] = "Groq network request failed."
            raise SafetyStop("Groq network request failed.") from None
        finally:
            emit("request", **row)

    try:
        isolate_environment()
        os.environ.pop("HOSTED_LANGSERVE_PROJECT_NAME", None)
        settings = get_settings()
        key_present = bool(settings.groq_api_key and settings.groq_api_key.get_secret_value().strip())
        require(key_present, "Groq credential is missing or blank.")
        require((settings.groq_model or "").strip() == _MODEL, "Unexpected configured Groq model.")
        require(settings.max_agent_steps == 12, "Unexpected max_agent_steps.")
        require(settings.langsmith_tracing is False, "Configuration enables tracing.")
        settings = Settings.model_validate({
            **settings.model_dump(exclude={"jsearch_api_key", "langsmith_api_key"}),
            "max_retries": 0,
        })
        require(settings.max_retries == 0 and settings.max_agent_steps == 12
                and settings.langsmith_tracing is False, "Unexpected validated smoke configuration.")
        for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING",
                     "LANGCHAIN_TRACING_V2", "LANGCHAIN_HANDLER"):
            os.environ[name] = "false"

        request = CareerRequest(services=[_SERVICE], target_role="Junior AI Engineer", experience_level="entry")
        with (
            httpx.Client(trust_env=False, follow_redirects=False, timeout=30.0,
                         transport=httpx.HTTPTransport(trust_env=False, retries=0)) as direct,
            tracing_context(enabled=False, parent=False),
            patch.object(httpx.Client, "send", guarded_send),
            patch.object(httpx.AsyncClient, "send", blocked_http),
            patch.object(requests.sessions.Session, "send", blocked_http),
            patch.object(workflow, "fetch_jobs", block_search),
            patch.object(workflow, "build_career_graph", monitored_graph),
            patch.object(workflow, "synthesize_career_draft", monitored_synthesis),
        ):
            verify_tracing_disabled()
            llm = get_groq_llm(settings)
            defaults = llm._default_params
            # ChatGroq 1.2.1 normalizes zero temperature during construction.
            expected_temperature = 1e-8 if settings.temperature == 0.0 else settings.temperature
            require(llm.model_name == _MODEL and llm.max_retries == 0
                    and llm.temperature == expected_temperature and not llm.streaming,
                    "Unexpected effective model configuration.")
            require(all(defaults.get(name) is None for name in (
                "reasoning_effort", "reasoning_format", "include_reasoning", "max_tokens", "max_completion_tokens",
            )), "Unexpected reasoning control or output cap.")

            convert = type(llm)._create_chat_result

            def check_usage(model, response, params):
                nonlocal checked, mismatched
                converted = convert(model, response, params)
                raw = usage(mapping(response if isinstance(response, dict) else response.model_dump()))
                expected = raw["reasoning_tokens"]
                if expected is not None:
                    with lock:
                        for generation in converted.generations:
                            metadata = mapping(getattr(generation.message, "usage_metadata", None))
                            actual = counter(mapping(metadata.get("output_token_details")).get("reasoning"))
                            if actual is not None:
                                checked += 1
                                mismatched += actual != expected
                return converted

            with patch.object(type(llm), "_create_chat_result", check_usage):
                emit("preflight", model=_MODEL, groq_key_present=key_present, tracing_disabled=True,
                     configured_temperature=settings.temperature, effective_temperature=llm.temperature,
                     max_retries=0, max_agent_steps=12,
                     output_mode="full_history", request_budget=_BUDGET, service=_SERVICE,
                     reasoning_effort="default", reasoning_format="default", wait_target_seconds=_WAIT_SECONDS)
                before_wait = perf_counter()
                sleep(_WAIT_SECONDS)
                waited = perf_counter() - before_wait
                started = perf_counter()
                try:
                    result = workflow.run_career(request=request, llm=llm, settings=settings)
                finally:
                    elapsed = perf_counter() - started
                require(isinstance(result, CareerResult), "Workflow returned an invalid result type.")
    except SafetyStop as exc:
        safety_stop, reason = True, exc.args[0]
    except SmokeFailure as exc:
        reason = exc.args[0]
    except Exception:
        reason = "Unexpected smoke script failure."

    emit(
        "summary", completed=result is not None, aborted=started is not None and result is None,
        stop_reason=reason, total_attempts=len(rows),
        successful_responses=sum(200 <= (row["http_status"] or 0) < 300 for row in rows),
        http_400=sum(row["http_status"] == 400 for row in rows),
        http_429=sum(row["http_status"] == 429 for row in rows),
        tokens=totals(rows),
        stages={label: totals([row for row in rows if row["stage"] == label])
                for label in ("graph", "synthesis", "unknown")},
        reasoning_cross_check={"checked": checked, "mismatched": mismatched},
        minimum_remaining_tokens=min(
            (row[_HEADERS[3]] for row in rows if row[_HEADERS[3]] is not None), default=None,
        ),
        token_limits=sorted({row[_HEADERS[2]] for row in rows if row[_HEADERS[2]] is not None}),
        workflow_seconds=round(elapsed, 3) if elapsed is not None else None,
        waited_seconds=round(waited, 3) if waited is not None else None,
        fetch_jobs_invocations=fetch_calls, safety_stop=safety_stop,
        budget_compliant=len(rows) <= _BUDGET and not budget_blocked,
        result=summarize_result(result),
    )
    return int(reason is not None)


if __name__ == "__main__":
    raise SystemExit(main())
