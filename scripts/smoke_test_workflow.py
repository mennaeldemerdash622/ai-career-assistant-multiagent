"""Measure one real Groq workflow run with synthetic inputs and a strict budget."""

import json
import logging
import os
import re
from threading import Lock
from time import perf_counter
from unittest.mock import patch

import httpx
import requests
from langsmith import tracing_context

import workflow
from core.models import CandidateProfile, CareerRequest, JobListing, JobSearchCriteria
from infra.config import Settings, get_settings
from infra.llm import get_groq_llm
from scripts.smoke_test_groq import (
    ENDPOINT, SafetyStop, SmokeFailure, blocked_http, isolate_environment,
    provider_diagnostic, require, verify_tracing_disabled,
)

_MAX_GROQ_REQUESTS = 15
_HEADERS = tuple(
    f"x-ratelimit-{metric}-{unit}"
    for unit in ("requests", "tokens") for metric in ("limit", "remaining")
)
_TOKENS = ("prompt_tokens", "completion_tokens")
_JOB_IDS = ["synthetic-provider-1", "local-job-2", "local-job-3"]
_STEP_ERROR = "Agent step limit reached."
_SYNTHESIS_ERROR = "Result synthesis failed."
_GRAPH_ERROR = "Agent execution failed."
_FIXED_ERRORS = {
    _STEP_ERROR, _SYNTHESIS_ERROR, _GRAPH_ERROR, "Job search failed.",
    "job_matching: candidate skills are required.",
    "job_matching: skill matching limited to first 3 jobs.",
}
_SERVICE_ERRORS = {
    "job_search": ("Target role is required.",),
    "cv_analysis": (
        "Candidate profile is required.", "Target job description is required.",
        "Candidate profile is required. Target job description is required.",
    ),
    "cover_letter": (
        "Candidate profile is required.", "Target role or target job title is required.",
        "Candidate profile is required. Target role or target job title is required.",
    ),
    "interview_questions": ("Target role or target job title is required.",),
}
_FIXED_ERRORS.update(
    f"{service}: {message}" for service, messages in _SERVICE_ERRORS.items() for message in messages
)
_FIXED_ERRORS.update(
    f"{service}: {message}"
    for service in ("cv_analysis", "cover_letter", "interview_questions")
    for message in ("no worker response available.", "no result produced.")
)
_JOB_ERROR = re.compile(
    r"job_matching: (?:duplicate job identifier for job|no job description for job|"
    r"skill extraction failed for job|no required skills identified for job) [1-3]\."
)


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def synthetic_inputs():
    request = CareerRequest(
        services=["job_search", "cv_analysis", "cover_letter", "interview_questions"],
        profile=CandidateProfile(
            source="manual", skills=["Python", "SQL", "Docker"],
            summary="Entry-level developer building small data workflows and test fixtures.",
            experience=[{
                "job_title": "Software Intern", "company": "Synthetic Studio A",
                "responsibilities": ["Wrote Python checks for synthetic records."],
            }],
            projects=[{"name": "Synthetic Data Dashboard", "technologies": ["Python", "SQL"]}],
        ),
        target_role="Junior AI Engineer",
        experience_level="entry",
        job_search_criteria=JobSearchCriteria(max_results=3),
        target_job=JobListing(
            title="Junior AI Engineer", company="Synthetic Studio B",
            description="Build Python data checks, query SQL datasets, and package jobs with Docker.",
        ),
    )
    sections = (
        "\n\nAbout the role\nJoin a small team maintaining internal data workflows for a "
        "fictional inventory platform. You will start with clearly scoped tasks and work "
        "with a teammate to understand how delivery decisions are made. The role includes "
        "time to review existing examples and discuss changes before they are released.\n\n"
        "Responsibilities\nMaintain small pieces of the workflow, verify that outputs match "
        "documented expectations, and record what you checked for the next reviewer. "
        "Contribute to a short weekly planning meeting and flag unexpected results so the team "
        "can decide whether a change should ship. Use sample datasets during development and "
        "keep notes on any assumptions you make about their structure.\n\n"
        "Qualifications\nWe welcome examples from coursework, independent projects, and "
        "internships. The skills in the opening requirements section are the only required "
        "technical skills for this role. We assess the examples you bring in context and provide "
        "a guided introduction to the team's existing processes.\n\n"
        "Working arrangements\nThe team schedules review time in advance and shares written "
        "notes after planning discussions. Initial assignments include a defined scope and "
        "expected deliverable. A designated teammate will review early changes and discuss "
        "feedback at regular intervals. The first month includes time to learn how work is "
        "prioritized and where to find examples of completed assignments.\n\n"
        "Hiring process\nAn introductory conversation will cover the role and your interests. "
        "A later interview will discuss one example of past work and how you decided it was "
        "ready to share. All examples in this posting refer to a fictional project."
    )
    jobs = [
        JobListing(
            job_id=_JOB_IDS[0] if index == 0 else None,
            title=title, company="Synthetic Studio C",
            description=f"Required technical skills\n{skills} are required. {focus}{sections}",
        )
        for index, (title, skills, focus) in enumerate((
            ("Junior Workflow Engineer", "Python and SQL", "Focus on validating daily inventory records."),
            ("Junior Platform Engineer", "Docker and Kubernetes", "Focus on packaging internal processing tasks."),
            ("Junior Systems Engineer", "Rust and Go", "Focus on maintaining a small processing service."),
        ))
    ]
    return request, jobs


def summarize_result(result):
    if result is None:
        return dict.fromkeys((
            "errors", "jobs", "job_matches", "matches", "cv_analysis", "cover_letter",
            "interview_questions", "trace_events", "associations_consistent",
            "scores_consistent", "expected_coverage_agrees", "step_limit_reached",
            "synthesis_failed", "graph_failed",
        ))

    matches = result.job_matches
    match_ids = [match.job_id for match in matches]
    expected = dict(zip(_JOB_IDS, (100.0, 50.0, 0.0), strict=True))
    return {
        "errors": [
            error if error in _FIXED_ERRORS or _JOB_ERROR.fullmatch(error)
            else "Unexpected workflow error."
            for error in result.errors
        ],
        "jobs": len(result.jobs), "job_matches": len(matches),
        "matches": [
            {"job_id": match.job_id if match.job_id in _JOB_IDS else None,
             "match_score": match.match_score}
            for match in matches
        ],
        "cv_analysis": result.cv_analysis is not None,
        "cover_letter": result.cover_letter is not None,
        "interview_questions": len(result.interview_questions),
        "trace_events": len(result.trace),
        "associations_consistent": (
            [job.job_id for job in result.jobs] == _JOB_IDS
            and len(match_ids) == len(set(match_ids)) and set(match_ids) <= set(_JOB_IDS)
        ),
        "scores_consistent": all(
            (count := len(match.matched_skills) + len(match.missing_requirements)) > 0
            and match.match_score == len(match.matched_skills) / count * 100
            for match in matches
        ) if matches else None,
        "expected_coverage_agrees": all(
            expected.get(match.job_id) == match.match_score for match in matches
        ) if matches else None,
        "step_limit_reached": _STEP_ERROR in result.errors,
        "synthesis_failed": _SYNTHESIS_ERROR in result.errors,
        "graph_failed": _GRAPH_ERROR in result.errors,
    }


def main():
    logging.disable(logging.CRITICAL)
    rows, search_calls = [], []
    lock = Lock()
    started = elapsed = result = reason = None
    original_send = httpx.Client.send

    try:
        isolate_environment()
        os.environ.pop("HOSTED_LANGSERVE_PROJECT_NAME", None)
        settings = get_settings()
        model = (settings.groq_model or "").strip()
        key_present = bool(settings.groq_api_key and settings.groq_api_key.get_secret_value().strip())
        require(key_present, "Groq credential is missing or blank.")
        require(bool(model), "Groq model is missing or blank.")
        require(settings.langsmith_tracing is False, "Configuration enables tracing.")
        require(settings.max_agent_steps == 12, "Effective max_agent_steps differs from 12.")
        settings = Settings.model_validate({
            **settings.model_dump(exclude={"jsearch_api_key", "langsmith_api_key"}),
            "max_retries": 0,
        })
        require(settings.max_retries == 0 and settings.max_agent_steps == 12
                and settings.langsmith_tracing is False, "Validated smoke settings are unsafe.")
        for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING",
                     "LANGCHAIN_TRACING_V2", "LANGCHAIN_HANDLER"):
            os.environ[name] = "false"

        request, jobs = synthetic_inputs()
        lengths = [len(job.description) for job in jobs]
        require(all(1500 <= length <= 2500 for length in lengths),
                "Synthetic job description length is out of range.")

        def fetch_jobs(query, **options):
            search_calls.append((query, options))
            if search_calls != [("entry Junior AI Engineer", {"max_results": 3})]:
                raise SafetyStop("Unexpected JSearch stub invocation.")
            return list(jobs)

        def guarded_send(client, outgoing, **kwargs):
            verify_tracing_disabled()
            if outgoing.url != ENDPOINT or outgoing.method != "POST":
                raise SafetyStop("Non-Groq or non-inference HTTP request blocked.")
            with lock:
                if len(rows) >= _MAX_GROQ_REQUESTS:
                    raise SafetyStop("Inference request budget exhausted.")
                row = {"request_index": len(rows) + 1, "http_status": None,
                       **dict.fromkeys((*_TOKENS, *_HEADERS, "provider_diagnostic", "network_failure"))}
                rows.append(row)
            kwargs["follow_redirects"] = False
            try:
                response = original_send(direct, outgoing, **kwargs)
                row["http_status"] = response.status_code
                for name in _HEADERS:
                    value = response.headers.get(name, "")
                    if value.isascii() and value.isdecimal() and len(value) <= 18:
                        row[name] = int(value)
                response.read()
                if response.status_code == 400:
                    row["provider_diagnostic"] = provider_diagnostic(response)
                elif not response.is_success:
                    raise SafetyStop("Groq returned an unsuccessful HTTP status.")
                else:
                    try:
                        payload = response.json()
                    except ValueError:
                        payload = None
                    usage = payload.get("usage") if isinstance(payload, dict) else None
                    if isinstance(usage, dict):
                        for name in _TOKENS:
                            value = usage.get(name)
                            if type(value) is int and value >= 0:
                                row[name] = value
                return response
            except httpx.RequestError:
                row["network_failure"] = "Groq network request failed."
                raise SafetyStop("Groq network request failed.") from None
            finally:
                emit("request", **row)

        with (
            httpx.Client(trust_env=False, follow_redirects=False, timeout=30.0,
                         transport=httpx.HTTPTransport(trust_env=False, retries=0)) as direct,
            tracing_context(enabled=False, parent=False),
            patch.object(httpx.Client, "send", guarded_send),
            patch.object(httpx.AsyncClient, "send", blocked_http),
            patch.object(requests.sessions.Session, "send", blocked_http),
            patch.object(workflow, "fetch_jobs", fetch_jobs),
        ):
            verify_tracing_disabled()
            llm = get_groq_llm(settings)
            require(llm.max_retries == 0, "SDK retries are enabled.")
            emit("preflight", model=model, groq_key_present=key_present, tracing=False,
                 max_retries=settings.max_retries, max_agent_steps=settings.max_agent_steps,
                 request_budget=_MAX_GROQ_REQUESTS, description_character_counts=lengths)
            started = perf_counter()
            try:
                result = workflow.run_career(request=request, llm=llm, settings=settings)
            finally:
                elapsed = perf_counter() - started
            require(len(search_calls) == 1, "Expected exactly one JSearch stub invocation.")
    except (SafetyStop, SmokeFailure) as exc:
        reason = exc.args[0]
    except Exception:
        reason = "Unexpected smoke script failure."

    completed = result is not None
    complete = bool(rows) and all(row[name] is not None for row in rows for name in _TOKENS)
    known = {name: sum(values) if (values := [row[name] for row in rows if row[name] is not None])
             else None for name in _TOKENS}
    total = sum(known.values()) if complete else None
    emit(
        "summary", completed=completed, aborted=started is not None and not completed,
        stop_reason=reason, total_requests=len(rows), usage_complete=complete,
        total_prompt_tokens=known["prompt_tokens"] if complete else None,
        total_completion_tokens=known["completion_tokens"] if complete else None,
        known_prompt_tokens=known["prompt_tokens"], known_completion_tokens=known["completion_tokens"],
        total_tokens=total, elapsed_seconds=round(elapsed, 3) if elapsed is not None else None,
        jsearch_stub_invocations=len(search_calls),
        minimum_remaining_tokens=min(
            (row[_HEADERS[3]] for row in rows if row[_HEADERS[3]] is not None), default=None,
        ),
        token_limits=sorted({row[_HEADERS[2]] for row in rows if row[_HEADERS[2]] is not None}),
        token_throughput_per_minute=round(total / (elapsed / 60), 2) if complete and elapsed else None,
        any_400_seen=any(row["http_status"] == 400 for row in rows),
        **summarize_result(result),
    )
    return int(reason is not None)


if __name__ == "__main__":
    raise SystemExit(main())
