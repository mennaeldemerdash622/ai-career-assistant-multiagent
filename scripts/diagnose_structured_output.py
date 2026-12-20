"""Compare structured-output methods on fixed, synthetic synthesis inputs."""

import logging
import os
from threading import Lock
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import requests
from langchain_core.messages import AIMessage
from langsmith import tracing_context

import workflow
from agents.supervisor import CareerDraft, synthesize_career_draft
from core.models import CareerRequest
from infra.config import Settings, get_settings
from infra.llm import get_groq_llm
from scripts.smoke_test_groq import (
    ENDPOINT, SafetyStop, SmokeFailure, blocked_http, isolate_environment, require,
    verify_tracing_disabled,
)
from scripts.smoke_test_single_service import _METRICS, mapping, measure_response
from scripts.smoke_test_workflow import _HEADERS, emit

_MODEL = "openai/gpt-oss-120b"
_BUDGET = 6
_UNSUPPORTED_CODES = {"unsupported_response_format", "response_format_not_supported"}
_LETTER = (
    "Dear Hiring Team,\n\n"
    "I am applying for the Junior AI Engineer role at Fictional Meadow Systems. "
    "I enjoy turning a loosely defined problem into a small experiment that a teammate can inspect "
    "and reproduce. I would welcome the opportunity to help your team make its internal data workflows "
    "easier to test and maintain.\n\n"
    "During a fictional internship at Alder Example Studio, I prepared sample inventory records for "
    "a simple classifier. I used Python and Pandas to clean the inputs, checked duplicate identifiers "
    "with SQL, and wrote down the assumptions behind our evaluation split. When the results changed "
    "after a data refresh, I compared both versions of the input and brought a short summary of the "
    "differences to a team review. That work taught me to make each check small enough to repeat rather "
    "than relying on one promising score.\n\n"
    "In a personal project, I compared two Scikit-learn baselines on synthetic support tickets. "
    "I recorded the preprocessing steps, reviewed examples that each baseline classified incorrectly, "
    "and explained where the test set was too narrow to support a broader conclusion. I also wrote "
    "a small validation script so someone else could rerun the experiment without guessing which "
    "columns were required. The project helped me understand how errors in data preparation can "
    "show up later as confusing model behavior.\n\n"
    "I am interested in this position because it combines practical engineering work with careful "
    "evaluation. As a junior colleague, I would ask for feedback early, keep my changes easy to review, "
    "and communicate uncertainty clearly when an experiment does not answer the original question. "
    "I would be happy to discuss how I approached the projects above and what I would improve in a "
    "second iteration. Thank you for considering my application.\n\n"
    "Sincerely,\nFictional Applicant"
)
_QUESTIONS = (
    "Technical: How would you check for data leakage?",
    "Technical: When would you use precision over accuracy?",
    "Technical: How would you handle missing values?",
    "Technical: Why separate validation and test data?",
    "Technical: How do you identify duplicate rows in SQL?",
    "Technical: What does overfitting look like?",
    "Technical: How would you reproduce a training run?",
    "Technical: How would you inspect an imbalanced dataset?",
    "Technical: What can a confusion matrix show?",
    "Technical: How would you test preprocessing code?",
    "Behavioral: How do you respond to code review?",
    "Behavioral: How do you communicate uncertainty?",
    "Behavioral: Describe how you learned a new tool.",
    "Behavioral: How would you handle conflicting feedback?",
    "Behavioral: How do you prioritize a blocked task?",
)


def describe(draft):
    cv, letter = draft.cv_analysis, draft.cover_letter
    return {
        "populated": {"cv_analysis": cv is not None, "cover_letter": letter is not None,
                      "interview_questions": bool(draft.interview_questions)},
        "list_counts": {
            **{name: len(getattr(cv, name)) if cv is not None else None
               for name in ("strengths", "weaknesses", "skills_not_mentioned", "suggestions")},
            "interview_questions": len(draft.interview_questions),
        },
        "characters": {
            "cv_summary": len(cv.summary) if cv is not None else None,
            "cv_list_items": {name: [len(item) for item in getattr(cv, name)] if cv is not None else None
                              for name in ("strengths", "weaknesses", "skills_not_mentioned", "suggestions")},
            "cover_letter": len(letter.content) if letter is not None else None,
            "cover_letter_target_role": len(letter.target_role) if letter and letter.target_role else None,
            "cover_letter_company": len(letter.company) if letter and letter.company else None,
            "interview_questions": [len(item.question) for item in draft.interview_questions],
        },
    }


def main():
    logging.disable(logging.CRITICAL)
    attempts = fetch_calls = 0
    active = reason = None
    lock = Lock()
    original_send = httpx.Client.send

    def block_search(*args, **kwargs):
        nonlocal fetch_calls
        fetch_calls += 1
        raise SafetyStop("Unexpected job search invocation.")

    def guarded_send(client, outgoing, **kwargs):
        nonlocal attempts
        verify_tracing_disabled()
        if outgoing.url != ENDPOINT or outgoing.method != "POST" or active is None:
            raise SafetyStop("Unexpected HTTP destination, method or execution phase.")
        with lock:
            if attempts >= _BUDGET or active["attempts"]:
                raise SafetyStop("Inference request budget exhausted.")
            attempts += 1
            active["attempts"] += 1
        kwargs["follow_redirects"] = False
        try:
            response = original_send(direct, outgoing, **kwargs)
            active["http_status"] = response.status_code
            response.read()
            measure_response(response, active)
            if response.status_code == 400:
                try:
                    error = mapping(mapping(response.json()).get("error"))
                except ValueError:
                    error = {}
                active["failed_generation_present"] = "failed_generation" in error
                code = error.get("code")
                if isinstance(code, str) and code in _UNSUPPORTED_CODES:
                    active["provider_diagnostic"]["code"] = code
            elif not response.is_success:
                raise SafetyStop("Groq rate-limited the request." if response.status_code == 429
                                 else "Groq returned an unsuccessful HTTP status.")
            return response
        except httpx.RequestError:
            raise SafetyStop("Groq network request failed.") from None

    def compare(name, service, method, messages):
        nonlocal active
        row = {"condition": name, "service": service, "method": method, "attempts": 0,
               **dict.fromkeys(("http_status", *_METRICS, *_HEADERS, "provider_diagnostic",
                                "failed_generation_present", "exception_class", "validated",
                                "passed", "errors", "structure"))}

        def with_structured_output(schema):
            try:
                runnable = llm.with_structured_output(schema, method=method)
            except Exception as exc:
                row["exception_class"] = type(exc).__name__
                raise

            def invoke(inputs):
                try:
                    draft = runnable.invoke(inputs)
                    row["validated"] = isinstance(draft, CareerDraft)
                    return draft
                except Exception as exc:
                    row["exception_class"] = type(exc).__name__
                    raise

            return SimpleNamespace(invoke=invoke)

        before = perf_counter()
        sleep(60)
        row["wait_seconds"] = round(perf_counter() - before, 3)
        before = perf_counter()
        active = row
        try:
            request = CareerRequest(services=[service], target_role="Junior AI Engineer")
            draft, errors = synthesize_career_draft(
                SimpleNamespace(with_structured_output=with_structured_output), request, messages,
            )
            row["errors"] = [error if error in {
                "Result synthesis failed.", f"{service}: no worker response available.",
                f"{service}: no result produced.",
            } else "Unexpected synthesis error." for error in errors]
            row["structure"] = describe(draft)
            row["passed"] = (row["attempts"] == 1 and row["validated"] and not errors
                             and row["structure"]["populated"][service])
            require(row["attempts"] == 1, "Condition did not make exactly one inference attempt.")
        except SafetyStop:
            row["exception_class"] = "SafetyStop"
            raise
        finally:
            row["seconds"] = round(perf_counter() - before, 3)
            active = None
            emit("condition", **row)
        return row["passed"]

    try:
        isolate_environment()
        os.environ.pop("HOSTED_LANGSERVE_PROJECT_NAME", None)
        settings = get_settings()
        require(bool(settings.groq_api_key and settings.groq_api_key.get_secret_value().strip()),
                "Groq credential is missing or blank.")
        require((settings.groq_model or "").strip() == _MODEL, "Unexpected configured Groq model.")
        require(settings.langsmith_tracing is False, "Configuration enables tracing.")
        settings = Settings.model_validate({
            **settings.model_dump(exclude={"jsearch_api_key", "langsmith_api_key"}), "max_retries": 0,
        })
        for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING",
                     "LANGCHAIN_TRACING_V2", "LANGCHAIN_HANDLER"):
            os.environ[name] = "false"
        require(1800 <= len(_LETTER) <= 3000 and len(_QUESTIONS) == 15,
                "Synthetic input sizes are outside the approved scope.")
        letter = [AIMessage(name="cover_letter_agent", content=_LETTER)]
        interview = [AIMessage(name="interview_preparation_agent", content="\n".join(_QUESTIONS))]
        with (
            httpx.Client(trust_env=False, follow_redirects=False, timeout=30.0,
                         transport=httpx.HTTPTransport(trust_env=False, retries=0)) as direct,
            tracing_context(enabled=False, parent=False),
            patch.object(httpx.Client, "send", guarded_send),
            patch.object(httpx.AsyncClient, "send", blocked_http),
            patch.object(requests.sessions.Session, "send", blocked_http),
            patch.object(workflow, "fetch_jobs", block_search),
        ):
            verify_tracing_disabled()
            llm = get_groq_llm(settings)
            expected_temperature = 1e-8 if settings.temperature == 0.0 else settings.temperature
            require(llm.model_name == _MODEL and llm.max_retries == 0 and not llm.streaming
                    and llm.temperature == expected_temperature,
                    "Unexpected effective model configuration.")
            require(all(llm._default_params.get(name) is None for name in (
                "reasoning_effort", "reasoning_format", "include_reasoning", "max_tokens", "max_completion_tokens",
            )), "Unexpected reasoning control or output cap.")
            emit("preflight", model=_MODEL, tracing_disabled=True, max_retries=0, budget=_BUDGET,
                 configured_temperature=settings.temperature, effective_temperature=llm.temperature,
                 letter_chars=len(_LETTER), input_interview_questions=len(_QUESTIONS))
            compare("control", "cover_letter", "function_calling", letter)
            if compare("schema", "cover_letter", "json_schema", letter):
                alternative = "json_schema"
            elif compare("json", "cover_letter", "json_mode", letter):
                alternative = "json_mode"
            else:
                alternative = None
            if alternative:
                compare("interview", "interview_questions", alternative, interview)
    except (SafetyStop, SmokeFailure) as exc:
        reason = exc.args[0]
    except Exception:
        reason = "Unexpected diagnostic failure."
    emit("summary", attempts=attempts, fetch_jobs_invocations=fetch_calls, stop_reason=reason)
    return int(reason is not None)


if __name__ == "__main__":
    raise SystemExit(main())
