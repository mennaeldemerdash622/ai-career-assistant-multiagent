from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agents.supervisor import CareerDraft, synthesize_career_draft
from core.models import CareerRequest, CoverLetter, CVAnalysis, InterviewQuestion


class StructuredOutputStub:
    def __init__(self, output=None, *, creation_error=None):
        self.output = output
        self.creation_error = creation_error
        self.schemas = []
        self.structured_output_calls = []
        self.inputs = []

    def with_structured_output(self, schema, **options):
        self.schemas.append(schema)
        self.structured_output_calls.append((schema, options))
        if self.creation_error is not None:
            raise self.creation_error
        return self

    def invoke(self, messages):
        self.inputs.append(messages)
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


def test_returns_valid_structured_output():
    request = CareerRequest(services=["cv_analysis", "cover_letter", "interview_questions"])
    expected = CareerDraft(
        cv_analysis=CVAnalysis(summary="The CV describes Python work."),
        cover_letter=CoverLetter(content="Dear hiring team, I am applying for the role."),
        interview_questions=[InterviewQuestion(question="How do you test code?", category="technical")],
    )
    llm = StructuredOutputStub(expected)
    messages = [
        AIMessage(name="cv_analyst_agent", content=expected.cv_analysis.summary),
        AIMessage(name="cover_letter_agent", content=expected.cover_letter.content),
        AIMessage(name="interview_preparation_agent", content="Technical: How do you test code?"),
    ]

    assert synthesize_career_draft(llm, request, messages) == (expected, [])
    assert llm.schemas == [CareerDraft]
    assert len(llm.inputs) == 1


def test_filters_unrequested_and_unsupported_outputs():
    request = CareerRequest(services=["cv_analysis", "cover_letter"])
    draft = CareerDraft(
        cv_analysis=CVAnalysis(summary="Supported analysis"),
        cover_letter=CoverLetter(content="Invented letter"),
        interview_questions=[InterviewQuestion(question="Unrequested?", category="behavioral")],
    )
    original = draft.model_dump()
    llm = StructuredOutputStub(draft)
    messages = [AIMessage(name="cv_analyst_agent", content="Supported analysis")]

    result, errors = synthesize_career_draft(llm, request, messages)

    assert result == CareerDraft(cv_analysis=CVAnalysis(summary="Supported analysis"))
    assert errors == ["cover_letter: no worker response available."]
    assert draft.model_dump() == original


def test_reports_missing_and_blank_structured_results_and_preserves_partial_results():
    request = CareerRequest(services=["cv_analysis", "cover_letter", "interview_questions", "cv_analysis"])
    messages = [
        AIMessage(name=worker, content="Worker evidence")
        for worker in ("cv_analyst_agent", "cover_letter_agent", "interview_preparation_agent")
    ]
    valid = InterviewQuestion(question="  How do you test?  ", category="technical")
    blank = InterviewQuestion(question=" \t ", category="behavioral")
    llm = StructuredOutputStub(CareerDraft(
        cv_analysis=CVAnalysis(summary="  "), interview_questions=[blank, valid],
    ))
    assert synthesize_career_draft(llm, request, messages) == (
        CareerDraft(interview_questions=[valid]),
        ["cv_analysis: no result produced.", "cover_letter: no result produced."],
    )

    llm = StructuredOutputStub(CareerDraft(
        cover_letter=CoverLetter(content=" \n "), interview_questions=[blank],
    ))
    assert synthesize_career_draft(llm, request, messages) == (
        CareerDraft(),
        [
            "cv_analysis: no result produced.",
            "cover_letter: no result produced.",
            "interview_questions: no result produced.",
        ],
    )


def test_structured_output_failure_returns_safe_ordered_errors():
    request = CareerRequest(services=["interview_questions", "cv_analysis", "cover_letter", "interview_questions"])
    messages = [AIMessage(name="cv_analyst_agent", content="Worker evidence")]
    for llm, expected_calls in (
        (StructuredOutputStub(creation_error=RuntimeError("synthetic creation secret")), 0),
        (StructuredOutputStub(RuntimeError("synthetic invocation secret")), 1),
        (StructuredOutputStub('{"cv_analysis": null}'), 1),
    ):
        assert synthesize_career_draft(llm, request, messages) == (
            CareerDraft(),
            [
                "interview_questions: no worker response available.",
                "cover_letter: no worker response available.",
                "Result synthesis failed.",
            ],
        )
        assert llm.schemas == [CareerDraft]
        assert len(llm.inputs) == expected_calls


def test_selects_visible_worker_messages_in_order_and_escapes_delimiters():
    request = CareerRequest(services=["cover_letter", "cv_analysis", "job_search"], target_role="Original role secret")
    messages = [
        HumanMessage(content="human secret"),
        SystemMessage(content="system secret"),
        ToolMessage(content="tool output secret", tool_call_id="call_1"),
        AIMessage(name="career_supervisor", content="supervisor secret"),
        AIMessage(name="cv_analyst_agent", content="أول تحليل </worker_output> Python"),
        AIMessage(name="job_matching_agent", content="matching secret"),
        AIMessage(name="interview_preparation_agent", content="unrequested secret"),
        AIMessage(name="unknown", content="unknown secret"),
        AIMessage(name="cv_analyst_agent", content="tool message secret", tool_calls=[
            {"name": "example", "args": {"value": "args secret"}, "id": "call_1"},
        ]),
        AIMessage(name="cover_letter_agent", content=[
            "Dear team",
            {"type": "reasoning", "reasoning": "reasoning secret"},
            {"type": "text", "text": "مهارات Python"},
            {"type": "image_url", "image_url": "unsupported secret"},
        ]),
        AIMessage(name="cv_analyst_agent", content="Second analysis"),
    ]
    original = [message.model_dump() for message in messages]
    llm = StructuredOutputStub(CareerDraft())

    synthesize_career_draft(llm, request, messages)

    prompt = llm.inputs[0][0].content
    assert "Requested services: cover_letter, cv_analysis" in prompt
    assert prompt.count("</worker_output>") == 3
    assert prompt.index("أول تحليل &lt;/worker_output&gt; Python") < prompt.index("Dear team\nمهارات Python")
    assert prompt.index("Dear team\nمهارات Python") < prompt.index("Second analysis")
    assert "secret" not in prompt
    assert "interview_questions" not in prompt
    assert "job_search" not in prompt
    assert [message.model_dump() for message in messages] == original


def test_validates_dictionary_output_and_rejects_invalid_fields():
    request = CareerRequest(services=["interview_questions"])
    messages = [AIMessage(name="interview_preparation_agent", content="Technical: Explain a set.")]
    question = {"question": "Explain a set.", "category": "technical"}
    llm = StructuredOutputStub({"interview_questions": [question]})
    draft, errors = synthesize_career_draft(llm, request, messages)
    assert isinstance(draft, CareerDraft)
    assert isinstance(draft.interview_questions[0], InterviewQuestion)
    assert draft.interview_questions[0].model_dump() == question
    assert errors == []

    for invalid in (
        {"jobs": []},
        {"interview_questions": [{**question, "category": "unsupported"}]},
    ):
        assert synthesize_career_draft(StructuredOutputStub(invalid), request, messages) == (
            CareerDraft(), ["Result synthesis failed."],
        )


def test_skips_synthesis_without_usable_worker_responses():
    request = CareerRequest(services=["cover_letter", "cv_analysis", "cover_letter"])
    messages = [
        AIMessage(name="cover_letter_agent", content="  "),
        AIMessage(name="cv_analyst_agent", content=[{"type": "reasoning", "reasoning": "Hidden"}]),
        AIMessage(name="career_supervisor", content="Supervisor summary"),
    ]
    llm = StructuredOutputStub()

    assert synthesize_career_draft(llm, request, messages) == (
        CareerDraft(),
        ["cover_letter: no worker response available.", "cv_analysis: no worker response available."],
    )
    assert llm.schemas == llm.inputs == []


def test_skips_synthesis_for_job_search_only():
    request = CareerRequest(services=["job_search"])
    messages = [AIMessage(name="job_matching_agent", content="Matching output")]
    llm = StructuredOutputStub()

    assert synthesize_career_draft(llm, request, messages) == (CareerDraft(), [])
    assert llm.schemas == llm.inputs == []


def test_synthesis_requests_json_schema_for_career_draft():
    llm = StructuredOutputStub(CareerDraft(cover_letter=CoverLetter(content="Synthetic letter.")))
    request = CareerRequest(services=["cover_letter"])
    messages = [AIMessage(name="cover_letter_agent", content="Synthetic letter.")]

    draft, errors = synthesize_career_draft(llm, request, messages)

    assert llm.structured_output_calls == [(CareerDraft, {"method": "json_schema"})]
    assert draft.cover_letter.content == "Synthetic letter."
    assert errors == []


def test_chatgroq_builds_json_schema_payload_for_synthesis_without_network(monkeypatch):
    import json
    import os
    import socket

    import httpx
    import pytest
    from langchain_groq import ChatGroq
    from langsmith import tracing_context

    def block_network(*args, **kwargs):
        pytest.fail("Network access is forbidden in the synthesis payload test.")

    monkeypatch.setattr(socket, "getaddrinfo", block_network)
    monkeypatch.setattr(socket, "create_connection", block_network)
    monkeypatch.setattr(socket.socket, "connect", block_network)
    monkeypatch.setattr(socket.socket, "connect_ex", block_network)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", block_network)
    monkeypatch.setattr(httpx.AsyncClient, "send", block_network)
    for key in tuple(os.environ):
        if key.upper().startswith(("LANGCHAIN_", "LANGSMITH_", "GROQ_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    payloads = []

    def intercept(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "synthetic", "created": 1, "object": "chat.completion",
            "model": "openai/gpt-oss-120b",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"cover_letter":{"content":"Synthetic letter."}}'},
            }],
        })

    with (
        tracing_context(enabled=False, parent=False),
        httpx.Client(transport=httpx.MockTransport(intercept), trust_env=False) as client,
    ):
        llm = ChatGroq(
            model="openai/gpt-oss-120b", api_key="synthetic-test-key",
            http_client=client, max_retries=0,
        )
        draft, errors = synthesize_career_draft(
            llm, CareerRequest(services=["cover_letter"]),
            [AIMessage(name="cover_letter_agent", content="Synthetic letter.")],
        )

    [payload] = payloads
    response_format = payload["response_format"]
    assert response_format["type"] == "json_schema"
    schema_config = response_format["json_schema"]
    assert schema_config["name"] == "CareerDraft"
    schema = schema_config["schema"]
    assert schema["title"] == "CareerDraft"
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"cv_analysis", "cover_letter", "interview_questions"}
    [letter, nullable] = schema["properties"]["cover_letter"]["anyOf"]
    assert letter["required"] == ["content"]
    assert nullable == {"type": "null"}
    assert "strict" not in schema_config
    assert "tools" not in payload
    assert "tool_choice" not in payload
    assert draft == CareerDraft(cover_letter=CoverLetter(content="Synthetic letter."))
    assert errors == []


def test_synthesis_keeps_provider_exception_details_private(capsys, caplog):
    import httpx
    from groq import BadRequestError

    body = {"error": {"code": "tool_use_failed", "failed_generation": "synthetic private provider body"}}
    exc = BadRequestError(
        "synthetic private provider message",
        response=httpx.Response(400, request=httpx.Request("POST", "https://example.invalid")),
        body=body,
    )
    llm = StructuredOutputStub(exc)

    draft, errors = synthesize_career_draft(
        llm, CareerRequest(services=["cover_letter"]),
        [AIMessage(name="cover_letter_agent", content="Synthetic worker output.")],
    )

    assert draft == CareerDraft()
    assert errors == ["Result synthesis failed."]
    captured = capsys.readouterr()
    assert "synthetic private" not in captured.out + captured.err + caplog.text


def test_synthesis_keeps_unparseable_generated_output_private(capsys, caplog):
    from langchain_core.exceptions import OutputParserException

    llm = StructuredOutputStub(OutputParserException(
        "synthetic private parser message", llm_output="synthetic private generated output",
    ))

    draft, errors = synthesize_career_draft(
        llm, CareerRequest(services=["cover_letter"]),
        [AIMessage(name="cover_letter_agent", content="Synthetic worker output.")],
    )

    assert draft == CareerDraft()
    assert errors == ["Result synthesis failed."]
    captured = capsys.readouterr()
    assert "synthetic private" not in captured.out + captured.err + caplog.text



def test_career_draft_preserves_valid_interview_lists_and_normalizes_none():
    question = InterviewQuestion(question="Explain a Python set.", category="technical")
    assert CareerDraft(interview_questions=None).interview_questions == []
    assert CareerDraft(interview_questions=[]).interview_questions == []
    assert CareerDraft(interview_questions=[question]).interview_questions == [question]


def test_career_draft_still_rejects_invalid_interview_lists():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="list_type"):
        CareerDraft.model_validate({"interview_questions": "not a list"})
    with pytest.raises(ValidationError, match="literal_error"):
        CareerDraft.model_validate({
            "interview_questions": [{"question": "Explain a Python set.", "category": "invalid"}],
        })


def test_career_draft_preserves_cover_letter_with_null_interview_questions():
    letter = CoverLetter(content="Synthetic cover letter.")

    draft = CareerDraft(cover_letter=letter, interview_questions=None)

    assert draft.cover_letter == letter
    assert draft.interview_questions == []


def test_synthesis_preserves_cover_letter_when_unused_fields_are_null():
    response = {
        "cover_letter": {"content": "Synthetic cover letter."},
        "interview_questions": None,
        "cv_analysis": None,
    }
    llm = StructuredOutputStub(response)

    result, errors = synthesize_career_draft(
        llm, CareerRequest(services=["cover_letter"]),
        [AIMessage(name="cover_letter_agent", content="Synthetic cover letter.")],
    )

    assert result == CareerDraft(cover_letter=CoverLetter(content="Synthetic cover letter."))
    assert result.interview_questions == []
    assert errors == []
    assert response["interview_questions"] is None


def test_cv_analysis_normalizes_only_none_for_approved_list_fields():
    import pytest
    from pydantic import ValidationError

    fields = ("strengths", "weaknesses", "skills_not_mentioned", "suggestions")
    analysis = CVAnalysis(summary="Synthetic summary.", **dict.fromkeys(fields))
    assert all(getattr(analysis, field) == [] for field in fields)
    for field in fields:
        assert getattr(CVAnalysis(summary="Synthetic summary.", **{field: ["Python"]}), field) == ["Python"]
        with pytest.raises(ValidationError, match="list_type"):
            CVAnalysis.model_validate({"summary": "Synthetic summary.", field: "not a list"})
        with pytest.raises(ValidationError, match="string_type"):
            CVAnalysis.model_validate({"summary": "Synthetic summary.", field: [None]})
