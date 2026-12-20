"""Measure one cover-letter workflow against Groq with sanitized output."""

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
from core.models import CandidateProfile, CareerRequest, CareerResult, JobListing
from core.rules import check_service_requirements
from infra.config import Settings, get_settings
from infra.llm import get_groq_llm
from scripts.smoke_test_groq import (
    ENDPOINT, SafetyStop, SmokeFailure, blocked_http, isolate_environment,
    require, verify_tracing_disabled,
)
from scripts.smoke_test_single_service import counter, mapping, measure_response, totals, usage
from scripts.smoke_test_workflow import (
    _FIXED_ERRORS, _GRAPH_ERROR, _HEADERS, _STEP_ERROR, _SYNTHESIS_ERROR, emit,
)

_MODEL = "openai/gpt-oss-120b"
_SERVICE = "cover_letter"
_WORKER = "cover_letter_agent"
_BUDGET = 8
_WAIT_SECONDS = 60
_METRICS = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens")



def synthetic_request():
    return CareerRequest(
        services=[_SERVICE],
        target_role="Junior AI Engineer",
        experience_level="entry",
        profile=CandidateProfile(
            source="manual",
            full_name="Mira Testwell",
            skills=["Python", "SQL", "Machine Learning", "Pandas", "Scikit-learn"],
            experience=[{
                "job_title": "Machine Learning Intern",
                "company": "Fictional Lantern Analytics",
                "employment_type": "internship",
                "start_date": "2025-06",
                "end_date": "2025-08",
                "responsibilities": [
                    "Cleaned sample inventory data using Pandas and checked records with SQL.",
                    "Documented a baseline classifier and its evaluation results.",
                ],
            }],
            education=[{
                "institution": "Fictional Aster Institute",
                "degree": "BSc",
                "field_of_study": "Computer Science",
            }],
            projects=[{
                "name": "Support Ticket Classifier",
                "description": "Compared baseline models on synthetic tickets and reviewed misclassifications.",
                "technologies": ["Python", "Pandas", "Scikit-learn"],
            }],
        ),
        target_job=JobListing(
            title="Junior AI Engineer", company="Fictional Cedar Signal",
            description=(
                "Our applied AI team builds small machine learning features for an internal operations "
                "platform. As a Junior AI Engineer, you will help prepare datasets, train baseline models, "
                "and document evaluation results with support from a more experienced engineer. "
                "Your first assignments will focus on validating inputs, investigating misclassified "
                "examples, and maintaining reproducible experiments.\n\n"
                "Responsibilities include writing Python code, querying sample records with SQL, and using "
                "Pandas to clean and inspect tabular data. You will use Scikit-learn to compare simple "
                "models, select evaluation metrics appropriate to the task, and communicate assumptions "
                "in short technical notes. You will contribute tests for data preparation and flag "
                "quality issues before results are shared.\n\n"
                "We are looking for foundational knowledge of machine learning and an example from "
                "coursework, an internship, or a personal project. We value clear explanations of the "
                "steps you took and how you interpreted results. Familiarity with version control is "
                "helpful. Pairing, code review, and written feedback are part of the team's routine."
            ),
        ),
    )


def consistency(actual, expected):
    return actual.strip().casefold() == expected.strip().casefold() if actual is not None else None


def summarize_result(result, request):
    if result is None:
        return dict.fromkeys((
            "cover_letter", "cover_letter_chars", "cover_letter_words", "target_role_consistent",
            "company_consistent", "cv_analysis", "interview_questions", "jobs", "job_matches",
            "trace_events", "errors", "step_limit_reached", "graph_failed", "synthesis_failed",
            "outputs_complete",
        ))
    letter = result.cover_letter
    return {
        "cover_letter": letter is not None,
        "cover_letter_chars": len(letter.content) if letter is not None else None,
        "cover_letter_words": len(letter.content.split()) if letter is not None else None,
        "target_role_consistent": consistency(letter.target_role, request.target_role)
        if letter is not None else None,
        "company_consistent": consistency(letter.company, request.target_job.company)
        if letter is not None else None,
        "cv_analysis": result.cv_analysis is not None,
        "interview_questions": len(result.interview_questions),
        "jobs": len(result.jobs), "job_matches": len(result.job_matches), "trace_events": len(result.trace),
        "errors": [error if error in _FIXED_ERRORS else "Unexpected workflow error." for error in result.errors],
        "step_limit_reached": _STEP_ERROR in result.errors,
        "graph_failed": _GRAPH_ERROR in result.errors,
        "synthesis_failed": _SYNTHESIS_ERROR in result.errors,
        "outputs_complete": (
            letter is not None and bool(letter.content.strip())
            and result.cv_analysis is None and not result.interview_questions
            and not result.jobs and not result.job_matches and bool(result.trace)
        ),
    }


def main():
    logging.disable(logging.CRITICAL)
    lock = Lock()
    rows = []
    stage = "unknown"
    fetch_calls = checked = mismatched = 0
    started = elapsed = waited = result = reason = request = None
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

        request = synthetic_request()
        description_chars = len(request.target_job.description)
        profile_json_chars = len(request.profile.model_dump_json(exclude_defaults=True))
        require(1000 <= description_chars <= 1500, "Synthetic job description length is out of range.")
        require(check_service_requirements(request)["ready"], "Synthetic cover-letter request is not ready.")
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
                     max_retries=0, max_agent_steps=12, profile_json_chars=profile_json_chars,
                     job_description_chars=description_chars,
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
        result=summarize_result(result, request),
    )
    return int(reason is not None)


if __name__ == "__main__":
    raise SystemExit(main())
