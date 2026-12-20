import socket
from types import SimpleNamespace

import dotenv
import pytest

import main
import workflow
from core.models import CVAnalysis, CareerRequest, CareerResult, CoverLetter, InterviewQuestion
from infra import config, llm


@pytest.fixture(autouse=True)
def offline_cli(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("Unexpected network call in the CLI tests.")

    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)

    settings = config.Settings(
        _env_file=None, groq_api_key="synthetic-key",
        groq_model="synthetic-model", langsmith_tracing=False,
    )
    result = CareerResult(
        cover_letter=CoverLetter(content="Synthetic generated cover letter."),
        cv_analysis=CVAnalysis(summary="Synthetic generated CV analysis."),
        interview_questions=[InterviewQuestion(question="Synthetic generated question?", category="technical")],
    )
    calls = []
    model = object()

    def load_dotenv(*, override):
        calls.append(("dotenv", override))

    def get_settings(*, load_dotenv_file):
        calls.append(("settings", load_dotenv_file))
        return settings

    def configure_langsmith(received):
        assert received is settings
        assert received.langsmith_tracing is False
        calls.append(("tracing", received.langsmith_tracing))

    def get_groq_llm(received):
        assert received is settings
        calls.append(("factory",))
        return model

    def run_career(request, received_model, received_settings):
        assert isinstance(request, CareerRequest)
        assert received_model is model
        assert received_settings is settings
        calls.append(("workflow", request.services))
        return result

    monkeypatch.setattr(dotenv, "load_dotenv", load_dotenv)
    monkeypatch.setattr(config, "get_settings", get_settings)
    monkeypatch.setattr(llm, "configure_langsmith", configure_langsmith)
    monkeypatch.setattr(llm, "get_groq_llm", get_groq_llm)
    monkeypatch.setattr(workflow, "run_career", run_career)
    return SimpleNamespace(calls=calls, settings=settings, result=result)


def test_help_lists_sample_choices_and_job_search_quota(capsys, offline_cli):
    assert main.main(["--help"]) == 0
    output = capsys.readouterr().out
    assert "missing_requirements" in output
    assert "JSEARCH_API_KEY" in output
    assert "monthly quota" in output
    assert offline_cli.calls == []


def test_valid_sample_runs_once_with_configuration_in_order(capsys, offline_cli):
    assert main.main(["--case", "cover_letter"]) == 0

    assert offline_cli.calls == [
        ("dotenv", False), ("settings", False), ("tracing", False),
        ("factory",), ("workflow", ["cover_letter"]),
    ]
    captured = capsys.readouterr()
    assert "Requested services: cover_letter" in captured.out
    assert "token-per-minute limit" in captured.err


def test_unready_case_stops_before_settings_or_provider(capsys, offline_cli):
    assert main.main(["--case", "missing_requirements"]) == 1

    assert capsys.readouterr().err == "job_search: Target role is required.\n"
    assert not any(call[0] in {"factory", "workflow"} for call in offline_cli.calls)
    assert offline_cli.calls == [("dotenv", False)]


def test_invalid_case_does_not_echo_input_or_load_configuration(capsys, offline_cli):
    assert main.main(["--case", "../synthetic-private-path"]) == 1

    assert capsys.readouterr().err == "Invalid arguments. Use --help for usage.\n"
    assert offline_cli.calls == []


def test_bad_sample_files_report_fixed_errors(tmp_path, monkeypatch, capsys, offline_cli):
    monkeypatch.setattr(main, "_SAMPLE_DIR", tmp_path)
    path = tmp_path / "cover_letter.json"
    assert main.main(["--case", "cover_letter"]) == 1
    assert capsys.readouterr().err == "Sample case file was not found.\n"

    path.write_text('{"private":', encoding="utf-8")
    assert main.main(["--case", "cover_letter"]) == 1
    assert capsys.readouterr().err == "Sample case is not valid JSON.\n"

    path.write_text('{"services":["synthetic-private-service"]}', encoding="utf-8")
    assert main.main(["--case", "cover_letter"]) == 1
    assert capsys.readouterr().err == "Sample case does not match the request schema.\n"
    assert offline_cli.calls == [("dotenv", False)] * 3


def test_default_output_hides_generated_content_and_request_data(capsys, offline_cli):
    assert main.main(["--case", "cover_letter"]) == 0

    output = capsys.readouterr().out
    assert "Cover letter: yes" in output
    assert "CV analysis: yes" in output
    assert "Interview questions: 1" in output
    assert "Trace events: 0" in output
    assert "Synthetic generated" not in output
    assert "Orin" not in output
    assert "synthetic-key" not in output


def test_show_content_prints_available_generated_sections(capsys, offline_cli):
    assert main.main(["--case", "cover_letter", "--show-content"]) == 0

    output = capsys.readouterr().out
    assert "Synthetic generated cover letter." in output
    assert "Synthetic generated CV analysis." in output
    assert "Synthetic generated question?" in output
    assert "synthetic-key" not in output
    assert "Orin" not in output


def test_fixed_workflow_errors_do_not_change_completed_exit_code(capsys, offline_cli):
    offline_cli.result.errors = ["Result synthesis failed.", "Agent step limit reached."]

    assert main.main(["--case", "cover_letter"]) == 0

    output = capsys.readouterr().out
    assert output.splitlines()[-2:] == offline_cli.result.errors
    assert "synthetic-key" not in output


def test_provider_failure_and_missing_credentials_are_sanitized(monkeypatch, capsys, offline_cli):
    def fail(settings):
        raise ValueError("synthetic-key and " + repr(settings))

    monkeypatch.setattr(llm, "get_groq_llm", fail)
    assert main.main(["--case", "cv_analysis"]) == 1
    assert capsys.readouterr().err == "Provider initialization failed.\n"

    offline_cli.settings.groq_api_key = None
    assert main.main(["--case", "cv_analysis"]) == 1
    assert capsys.readouterr().err == "Groq credentials are required.\n"
    assert not any(call[0] == "workflow" for call in offline_cli.calls)


def test_enabled_tracing_is_rejected_before_provider_startup(capsys, offline_cli):
    offline_cli.settings.langsmith_tracing = True

    assert main.main(["--case", "cv_analysis"]) == 1

    assert capsys.readouterr().err == "Disable LangSmith tracing before running this CLI.\n"
    assert offline_cli.calls == [("dotenv", False), ("settings", False)]

def test_unexpected_workflow_error_propagates_unchanged(monkeypatch, capsys, offline_cli):
    error = RuntimeError("Synthetic workflow programming error")

    def fail(*args):
        raise error

    monkeypatch.setattr(workflow, "run_career", fail)
    with pytest.raises(RuntimeError) as caught:
        main.main(["--case", "cv_analysis"])

    assert caught.value is error
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_unexpected_provider_initialization_error_propagates(monkeypatch, capsys, offline_cli):
    error = RuntimeError("Synthetic provider programming error")

    def fail(settings):
        raise error

    monkeypatch.setattr(llm, "configure_langsmith", fail)
    with pytest.raises(RuntimeError) as caught:
        main.main(["--case", "cv_analysis"])

    assert caught.value is error
    assert capsys.readouterr().err == ""


def test_import_value_errors_are_outside_provider_initialization_handler(monkeypatch, capsys, offline_cli):
    import builtins

    original_import = builtins.__import__
    for module in ("infra.llm", "workflow"):
        error = ValueError("Synthetic import failure")

        def fail_import(name, *args, **kwargs):
            if name == module:
                raise error
            return original_import(name, *args, **kwargs)

        with monkeypatch.context() as scoped:
            scoped.setattr(builtins, "__import__", fail_import)
            with pytest.raises(ValueError) as caught:
                main.main(["--case", "cv_analysis"])

        assert caught.value is error
        assert capsys.readouterr().err == ""


def test_job_search_warns_before_settings_and_executes_with_credentials(monkeypatch, capsys, offline_cli):
    monkeypatch.setenv("JSEARCH_API_KEY", "synthetic-search-key")
    get_settings = config.get_settings

    def observe_warning(*, load_dotenv_file):
        assert capsys.readouterr().err == (
            "Warning: Job search requires JSEARCH_API_KEY and consumes the monthly JSearch request quota. "
            "It also adds Groq extraction requests.\n"
        )
        return get_settings(load_dotenv_file=load_dotenv_file)

    monkeypatch.setattr(config, "get_settings", observe_warning)
    assert main.main(["--case", "job_search"]) == 0
    assert offline_cli.calls[-1] == ("workflow", ["job_search"])


def test_interview_questions_does_not_print_job_search_warning(capsys, offline_cli):
    assert main.main(["--case", "interview_questions"]) == 0
    assert capsys.readouterr().err == ""


def test_job_search_warns_even_when_credentials_are_missing(monkeypatch, capsys, offline_cli):
    monkeypatch.delenv("JSEARCH_API_KEY", raising=False)

    assert main.main(["--case", "job_search"]) == 1

    assert capsys.readouterr().err.splitlines() == [
        "Warning: Job search requires JSEARCH_API_KEY and consumes the monthly JSearch request quota. "
        "It also adds Groq extraction requests.",
        "JSearch credentials are required for job search.",
    ]
    assert offline_cli.calls == [("dotenv", False), ("settings", False)]
