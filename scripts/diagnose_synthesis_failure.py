"""Observe one cover-letter synthesis without changing its result or error flow."""

import json
from types import SimpleNamespace
from unittest.mock import patch

from groq import APIError
from langchain_core.exceptions import OutputParserException
from langchain_groq import ChatGroq
from pydantic import ValidationError

from agents.supervisor import CareerDraft
from scripts import smoke_test_cover_letter as smoke
from scripts.smoke_test_single_service import mapping

_FIELDS = {
    "cv_analysis", "summary", "strengths", "weaknesses", "skills_not_mentioned", "suggestions",
    "cover_letter", "content", "target_role", "company", "interview_questions", "question", "category",
}
_TOP_FIELDS = {"cv_analysis", "cover_letter", "interview_questions"}
_ERROR_TYPES = {
    "extra_forbidden", "literal_error", "missing", "model_type", "model_attributes_type",
    "string_type", "list_type", "string_too_short", "string_too_long", "too_short", "too_long",
}
_JSON_TYPES = {dict: "object", list: "array", str: "string", bool: "boolean",
               int: "number", float: "number", type(None): "null"}


def json_type(value):
    return _JSON_TYPES.get(type(value), "other")


def structure(content, finish_reason):
    finish = finish_reason if finish_reason in ("length", "stop") else "other"
    if not isinstance(content, str):
        return {"finish_reason": finish, "assistant_content_type": json_type(content)}
    first, last = content.find("{"), content.rfind("}")
    before = content[:first] if first >= 0 else ""
    after = content[last + 1:] if last >= 0 else ""
    facts = {
        "finish_reason": finish, "character_length": len(content),
        "starts_with_object": content.startswith("{"), "markdown_fence": "```" in content,
        "text_before_object": bool(before.strip()), "characters_before_object": len(before) if first >= 0 else None,
        "text_after_object": bool(after.strip()), "characters_after_object": len(after) if last >= 0 else None,
    }
    try:
        decoded = json.loads(content)
    except json.JSONDecodeError:
        return {**facts, "json_loads_succeeded": False}
    obj = mapping(decoded)
    keys = sorted(_TOP_FIELDS.intersection(obj))
    extra = len(obj) - len(keys)
    letter = mapping(obj.get("cover_letter")).get("content")
    facts.update(
        json_loads_succeeded=True, json_root_type=json_type(decoded), top_level_keys=keys,
        top_level_types={key: json_type(obj[key]) for key in keys},
        unknown_top_level_key_count=extra,
        unknown_top_level_keys=["<redacted>"] * extra,
        nesting={
            key: ({"type": json_type(obj[key]), "item_types": sorted({json_type(item) for item in obj[key]})}
                  if isinstance(obj[key], list) else
                  {"type": json_type(obj[key]),
                   **({"field_types": {field: json_type(value) for field, value in obj[key].items()
                                       if field in _FIELDS}} if isinstance(obj[key], dict) else {})})
            for key in keys
        },
        cover_letter_content_chars=len(letter) if isinstance(letter, str) else None,
    )
    return facts


def exception_details(exc):
    validation = exc if isinstance(exc, ValidationError) else exc.__cause__
    details = {
        "class": type(exc).__name__, "module": type(exc).__module__,
        "is_output_parser_exception": isinstance(exc, OutputParserException),
        "is_pydantic_validation_error": isinstance(exc, ValidationError),
        "is_sdk_provider_error": isinstance(exc, APIError),
        "cause_class": type(exc.__cause__).__name__ if exc.__cause__ else None,
    }
    if isinstance(validation, ValidationError):
        details["validation_errors"] = [
            {"type": error["type"] if error["type"] in _ERROR_TYPES else "other",
             "loc": [part if type(part) is int or isinstance(part, str) and part in _FIELDS
                     else "<redacted>" for part in error["loc"]]}
            for error in validation.errors(include_url=False, include_context=False, include_input=False)
        ]
    return details


def diagnose(observed, summary):
    facts = observed.get("assistant", {})
    error = observed.get("exception") or {}
    result = summary["result"]
    errors = result["errors"] or []
    parsed = observed.get("returned_career_draft")
    stage = "unknown"
    parsing = validation = None
    if "validation_errors" in error:
        stage, parsing, validation = "pydantic_validation", True, False
    elif error.get("is_output_parser_exception"):
        stage = "output_parsing"
        if error.get("cause_class") == "JSONDecodeError":
            parsing = False
    elif error:
        stage = observed["exception_boundary"]
    elif parsed:
        parsing = validation = True
        if result["cover_letter"]:
            stage = "successful_synthesis"
        elif "cover_letter: no result produced." in errors:
            stage = ("post_parse_nonblank" if observed.get("parsed_letter_present")
                     and not observed.get("parsed_letter_nonblank") else "service_filtering_or_absent_result")
        elif "Result synthesis failed." in errors:
            stage = "production_revalidation_or_dump"
    if "cover_letter: no worker response available." in errors:
        stage = "missing_service_handling"
    indicators = []
    if facts.get("finish_reason") == "length":
        indicators.append("Truncation")
    if any(facts.get(name) for name in ("markdown_fence", "text_before_object", "text_after_object")):
        indicators.append("Formatting")
    if facts.get("json_loads_succeeded") is False:
        indicators.append("Invalid JSON")
    if facts.get("unknown_top_level_key_count") or any(
        item["type"] == "extra_forbidden" for item in error.get("validation_errors", [])
    ):
        indicators.append("Schema Mismatch")
    if validation is False:
        indicators.append("Validation Failure")
    if stage in ("post_parse_nonblank", "service_filtering_or_absent_result"):
        indicators.append("Post-parse Failure")
    primary = "Not Reproduced" if stage == "successful_synthesis" else next(iter(indicators), "Unknown")
    return {
        **observed, "installed_json_parsed": parsing, "pydantic_validated": validation,
        "indicators": indicators, "classification": primary, "production_stage": stage,
    }


def main():
    observed = {}
    measure_response = smoke.measure_response
    structured_output = ChatGroq.with_structured_output
    emit = smoke.emit

    def measure(response, row):
        measure_response(response, row)
        if row["stage"] != "synthesis":
            return
        try:
            payload = mapping(response.json())
            error = mapping(payload.get("error"))
            observed["failed_generation_present"] = "failed_generation" in error
            choices = payload.get("choices")
            if isinstance(choices, list) and choices:
                choice = mapping(choices[0])
                observed["assistant"] = structure(
                    mapping(choice.get("message")).get("content"), choice.get("finish_reason"),
                )
        except Exception:
            observed["structural_inspection_unavailable"] = True

    def record_exception(exc, boundary):
        try:
            observed["exception"] = exception_details(exc)
            observed["exception_boundary"] = boundary
        except Exception:
            observed["exception_inspection_unavailable"] = True

    def wrap(model, schema=None, **options):
        if schema is not CareerDraft or options.get("method") != "json_schema":
            return structured_output(model, schema, **options)
        try:
            runnable = structured_output(model, schema, **options)
        except Exception as exc:
            record_exception(exc, "runnable_construction")
            raise

        def invoke(*args, **kwargs):
            try:
                result = runnable.invoke(*args, **kwargs)
            except Exception as exc:
                record_exception(exc, "runnable_invocation")
                raise
            try:
                observed["returned_career_draft"] = isinstance(result, CareerDraft)
                if isinstance(result, CareerDraft):
                    letter = result.cover_letter
                    observed["parsed_letter_present"] = letter is not None
                    observed["parsed_letter_nonblank"] = bool(letter and letter.content.strip())
            except Exception:
                observed["result_inspection_unavailable"] = True
            return result

        return SimpleNamespace(invoke=invoke)

    def emit_with_diagnosis(event, **fields):
        if event == "preflight":
            fields["groq_key_present"] = True
            fields["synthesis_method"] = "json_schema"
        if event == "summary":
            emit("diagnosis", **diagnose(observed, fields))
            fields["exit_code"] = int(fields["stop_reason"] is not None)
        emit(event, **fields)

    with (
        patch.object(smoke, "_BUDGET", 6),
        patch.object(smoke, "measure_response", measure),
        patch.object(smoke, "emit", emit_with_diagnosis),
        patch.object(ChatGroq, "with_structured_output", wrap),
    ):
        return smoke.main()


if __name__ == "__main__":
    raise SystemExit(main())
