"""Run the career workflow for an approved synthetic sample case."""

import argparse
import json
import os
import sys
from pathlib import Path


_CASES = ("cv_analysis", "cover_letter", "interview_questions", "job_search", "missing_requirements")
_SAMPLE_DIR = Path(__file__).resolve().parent / "data" / "sample_cases"


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(1, "Invalid arguments. Use --help for usage.\n")


def main(argv=None):
    parser = _ArgumentParser(
        description="Run the career workflow for a synthetic sample case.",
        epilog="Job search requires JSEARCH_API_KEY and consumes the JSearch monthly quota.",
    )
    parser.add_argument("--case", choices=_CASES, required=True)
    parser.add_argument("--show-content", action="store_true", help="Display generated content.")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code

    from dotenv import load_dotenv
    from pydantic import ValidationError

    from core.models import CareerRequest
    from core.rules import check_service_requirements
    from infra.config import get_settings

    try:
        load_dotenv(override=False)
    except Exception:
        print("Environment configuration could not be loaded.", file=sys.stderr)
        return 1

    try:
        data = json.loads((_SAMPLE_DIR / f"{args.case}.json").read_text(encoding="utf-8"))
        request = CareerRequest.model_validate(data)
    except FileNotFoundError:
        print("Sample case file was not found.", file=sys.stderr)
        return 1
    except (json.JSONDecodeError, UnicodeError):
        print("Sample case is not valid JSON.", file=sys.stderr)
        return 1
    except OSError:
        print("Sample case could not be read.", file=sys.stderr)
        return 1
    except ValidationError:
        print("Sample case does not match the request schema.", file=sys.stderr)
        return 1

    readiness = check_service_requirements(request)
    if not readiness["ready"]:
        for service, reasons in readiness["missing"].items():
            print(f"{service}: {' '.join(reasons)}", file=sys.stderr)
        return 1

    if len(request.services) > 1 or "cover_letter" in request.services:
        print("Warning: This request may exceed the Groq free-tier token-per-minute limit.", file=sys.stderr)

    if "job_search" in request.services:
        print(
            "Warning: Job search requires JSEARCH_API_KEY and consumes the monthly JSearch request quota. "
            "It also adds Groq extraction requests.",
            file=sys.stderr,
        )

    try:
        settings = get_settings(load_dotenv_file=False)
    except Exception:
        print("Application configuration is invalid.", file=sys.stderr)
        return 1

    if settings.langsmith_tracing:
        print("Disable LangSmith tracing before running this CLI.", file=sys.stderr)
        return 1

    if "job_search" in request.services and not os.environ.get("JSEARCH_API_KEY", "").strip():
        print("JSearch credentials are required for job search.", file=sys.stderr)
        return 1

    if settings.groq_api_key is None or not settings.groq_api_key.get_secret_value().strip():
        print("Groq credentials are required.", file=sys.stderr)
        return 1

    from infra.llm import configure_langsmith, get_groq_llm
    from workflow import run_career

    try:
        configure_langsmith(settings)
        llm = get_groq_llm(settings)
    except ValueError:
        print("Provider initialization failed.", file=sys.stderr)
        return 1

    result = run_career(request, llm, settings)

    print(f"Requested services: {', '.join(request.services)}")
    print(f"Jobs: {len(result.jobs)}")
    print(f"Job matches: {len(result.job_matches)}")
    print(f"Interview questions: {len(result.interview_questions)}")
    print(f"CV analysis: {'yes' if result.cv_analysis is not None else 'no'}")
    print(f"Cover letter: {'yes' if result.cover_letter is not None else 'no'}")
    print(f"Trace events: {len(result.trace)}")
    for error in result.errors:
        print(error)

    if args.show_content:
        if result.cv_analysis is not None:
            print("CV analysis:")
            print(result.cv_analysis.model_dump_json(indent=2))
        if result.cover_letter is not None:
            print("Cover letter:")
            print(result.cover_letter.content)
        if result.interview_questions:
            print("Interview questions:")
            for question in result.interview_questions:
                print(f"- [{question.category}] {question.question}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())