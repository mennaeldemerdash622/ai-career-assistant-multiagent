import os
import socket
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError

import workflow
from agents.supervisor import CareerDraft
from core.models import CandidateProfile, CareerRequest, CareerResult, JobListing
from core.models import JobSearchCriteria
from infra.config import Settings
from infra.job_search import JobSearchError
from workflow import JobRequirements


@pytest.fixture(autouse=True)
def isolate_environment_and_network(monkeypatch):
    fields = {name.casefold() for name in Settings.model_fields}
    overrides = {
        "hosted_langserve_project_name", "http_proxy", "https_proxy", "all_proxy",
        "no_proxy", "ssl_cert_file", "ssl_cert_dir", "requests_ca_bundle", "curl_ca_bundle",
    }
    for key in tuple(os.environ):
        name = key.casefold()
        if name in fields | overrides or name.startswith(("langsmith_", "langchain_", "groq_")):
            monkeypatch.delenv(key)

    def block_network(*args, **kwargs):
        pytest.fail("Network access is forbidden in workflow tests.")

    monkeypatch.setattr(socket, "getaddrinfo", block_network)
    monkeypatch.setattr(socket, "create_connection", block_network)
    monkeypatch.setattr(socket.socket, "connect", block_network)
    monkeypatch.setattr(socket.socket, "connect_ex", block_network)


class GraphStub:
    def __init__(self, messages=(), error=None):
        self.messages = messages
        self.error = error
        self.builds = []
        self.invocations = []

    def build(self, llm, workers, *, output_mode):
        self.builds.append((llm, workers, output_mode))
        return self

    def invoke(self, inputs, *, config):
        self.invocations.append((inputs, config))
        if self.error is not None:
            raise self.error
        return {"messages": self.messages}


class StructuredOutputStub:
    def __init__(self, output=None):
        self.output = output
        self.schemas = []
        self.structured_output_calls = []
        self.invocations = []

    def with_structured_output(self, schema, **options):
        self.schemas.append(schema)
        self.structured_output_calls.append((schema, options))
        return self

    def invoke(self, inputs):
        self.invocations.append(inputs)
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


def unexpected_call(*args, **kwargs):
    pytest.fail("This execution path should not have been called.")


def test_runs_all_ready_services_in_requested_order(monkeypatch):
    request = CareerRequest(
        services=["cover_letter", "interview_questions", "cv_analysis"],
        profile=CandidateProfile(source="manual"),
        target_job=JobListing(title="Developer", description="Write Python code."),
    )
    llm = StructuredOutputStub({
        "cv_analysis": {"summary": "CV summary"},
        "cover_letter": {"content": "Example letter"},
        "interview_questions": [{"question": "Explain a set.", "category": "technical"}],
    })
    graph = GraphStub([
        AIMessage(name="cover_letter_agent", content="Example letter"),
        AIMessage(name="interview_preparation_agent", content="Technical: Explain a set."),
        AIMessage(name="cv_analyst_agent", content="CV summary"),
    ])
    monkeypatch.setattr(workflow, "build_career_graph", graph.build)
    settings = Settings(_env_file=None, max_agent_steps=9)

    result = workflow.run_career(request, llm, settings)

    assert graph.builds == [(
        llm, ["cover_letter_agent", "interview_preparation_agent", "cv_analyst_agent"], "full_history",
    )]
    [(inputs, config)] = graph.invocations
    assert config == {"recursion_limit": 9}
    [prompt] = inputs["messages"]
    assert isinstance(prompt, HumanMessage)
    assert prompt.content.startswith("Requested services: cover_letter, interview_questions, cv_analysis")
    assert llm.schemas == [CareerDraft]
    assert len(llm.invocations) == 1
    assert result.cv_analysis.summary == "CV summary"
    assert result.cover_letter.content == "Example letter"
    assert [question.question for question in result.interview_questions] == ["Explain a set."]
    assert result.trace and result.run_id
    assert result.errors == result.jobs == result.job_matches == []


def test_keeps_ready_results_when_another_service_is_missing_input(monkeypatch):
    request = CareerRequest(
        services=["cv_analysis", "interview_questions", "cv_analysis", "interview_questions"],
        target_role="Developer",
    )
    original = request.model_dump()
    llm = StructuredOutputStub({
        "cv_analysis": {"summary": "Unsupported CV summary"},
        "interview_questions": [{"question": "Explain a set.", "category": "technical"}],
    })
    graph = GraphStub([AIMessage(name="interview_preparation_agent", content="Explain a set.")])
    monkeypatch.setattr(workflow, "build_career_graph", graph.build)

    result = workflow.run_career(request, llm, Settings(_env_file=None))

    assert graph.builds == [(llm, ["interview_preparation_agent"], "full_history")]
    [(inputs, _)] = graph.invocations
    assert inputs["messages"][0].content.splitlines()[0] == "Requested services: interview_questions"
    [[synthesis_prompt]] = llm.invocations
    assert "Requested services: interview_questions" in synthesis_prompt.content
    assert "cv_analysis" not in synthesis_prompt.content
    assert result.errors == [
        "cv_analysis: Candidate profile is required. Target job description is required.",
    ]
    assert result.cv_analysis is None
    assert [question.question for question in result.interview_questions] == ["Explain a set."]
    assert request.model_dump() == original


def test_skips_execution_and_settings_when_no_service_is_ready(monkeypatch):
    for name in ("build_career_graph", "format_career_prompt", "synthesize_career_draft", "get_settings"):
        monkeypatch.setattr(workflow, name, unexpected_call)
    llm = StructuredOutputStub()

    result = workflow.run_career(CareerRequest(services=["cover_letter", "cv_analysis"]), llm)

    assert isinstance(result, CareerResult)
    assert result.errors == [
        "cover_letter: Candidate profile is required. Target role or target job title is required.",
        "cv_analysis: Candidate profile is required. Target job description is required.",
    ]
    assert result.trace == llm.schemas == llm.invocations == []


def test_graph_execution_errors_are_safe_and_skip_synthesis(monkeypatch):
    request = CareerRequest(services=["cover_letter", "interview_questions"], target_role="Developer")
    monkeypatch.setattr(workflow, "synthesize_career_draft", unexpected_call)
    llm = StructuredOutputStub()
    settings = Settings(_env_file=None)
    for error, message in (
        (RuntimeError("synthetic private exception"), "Agent execution failed."),
        (GraphRecursionError("synthetic private recursion detail"), "Agent step limit reached."),
    ):
        graph = GraphStub(error=error)
        monkeypatch.setattr(workflow, "build_career_graph", graph.build)

        result = workflow.run_career(request, llm, settings)

        assert isinstance(result, CareerResult)
        assert result.errors == ["cover_letter: Candidate profile is required.", message]
        assert result.trace == []
        assert "synthetic private" not in result.model_dump_json()
        assert len(graph.invocations) == 1
    assert llm.schemas == llm.invocations == []


def test_synthesis_failure_preserves_safe_trace_and_prior_errors(monkeypatch):
    request = CareerRequest(services=["cv_analysis", "interview_questions"], target_role="Developer")
    llm = StructuredOutputStub(RuntimeError("synthetic private synthesis detail"))
    graph = GraphStub([AIMessage(name="interview_preparation_agent", content="Synthetic private worker text")])
    monkeypatch.setattr(workflow, "build_career_graph", graph.build)

    result = workflow.run_career(request, llm, Settings(_env_file=None))

    assert result.errors == [
        "cv_analysis: Candidate profile is required. Target job description is required.",
        "Result synthesis failed.",
    ]
    assert [event.content for event in result.trace] == ["Response received"]
    assert result.cv_analysis is result.cover_letter is None
    assert result.interview_questions == []
    assert "private" not in result.model_dump_json().lower()
    assert len(llm.invocations) == 1


def test_resolves_default_settings_at_call_time_without_environment_changes(monkeypatch):
    calls = []
    settings = Settings(_env_file=None, max_agent_steps=17)

    def get_isolated_settings():
        calls.append(True)
        return settings

    monkeypatch.setattr(workflow, "get_settings", get_isolated_settings)
    graph = GraphStub([AIMessage(name="interview_preparation_agent", content="Explain a set.")])
    monkeypatch.setattr(workflow, "build_career_graph", graph.build)
    llm = StructuredOutputStub({"interview_questions": [{"question": "Explain a set.", "category": "technical"}]})
    request = CareerRequest(services=["interview_questions"], target_role="Developer")
    assert calls == []
    before = dict(os.environ)

    result = workflow.run_career(request, llm)

    assert dict(os.environ) == before
    assert calls == [True]
    assert graph.invocations[0][1] == {"recursion_limit": 17}
    assert result.errors == []


class FetchJobsStub:
    def __init__(self, jobs=(), error=None):
        self.jobs = jobs
        self.error = error
        self.calls = []

    def __call__(self, query, **options):
        self.calls.append((query, options))
        if self.error is not None:
            raise self.error
        return list(self.jobs)


class MatchingOutputStub:
    def __init__(self, requirements=(), draft=None):
        self.requirements = iter(requirements)
        self.draft = draft
        self.schemas = []
        self.structured_output_calls = []
        self.invocations = []

    def with_structured_output(self, schema, **options):
        assert schema in (JobRequirements, CareerDraft)
        self.schemas.append(schema)
        self.structured_output_calls.append((schema, options))

        def invoke(messages):
            self.invocations.append((schema, messages))
            output = next(self.requirements) if schema is JobRequirements else self.draft
            if isinstance(output, Exception):
                raise output
            return output

        return SimpleNamespace(invoke=invoke)


def test_searches_once_and_matches_with_the_exact_query_mapping(monkeypatch):
    description = "</job_description> Python & SQL required. " + "x" * 2100
    jobs = [
        JobListing(job_id="provider-1", title="HiddenTitle", company="HiddenCompany", description=description),
        JobListing(job_id="provider-2", title="Second", description="SQL required."),
    ]
    profile = CandidateProfile(source="manual", full_name="HiddenCandidate", skills=[" python "])
    criteria = JobSearchCriteria(experience_level="entry", work_mode="remote", location=" Cairo ", max_results=5)
    fetch = FetchJobsStub(jobs)
    monkeypatch.setattr(workflow, "fetch_jobs", fetch)
    llm = MatchingOutputStub([
        JobRequirements(required_skills=[" Python ", "python", "SQL"]),
        {"required_skills": ["SQL"]},
    ])
    result = workflow.run_career(
        CareerRequest(services=["job_search"], target_role=" AI Engineer ", experience_level="senior",
                      job_search_criteria=criteria, profile=profile),
        llm,
    )

    assert fetch.calls == [("entry AI Engineer remote in Cairo", {"max_results": 5})]
    assert result.jobs == jobs
    assert llm.schemas == [JobRequirements, JobRequirements]
    assert [match.job_id for match in result.job_matches] == ["provider-1", "provider-2"]
    assert [match.match_score for match in result.job_matches] == [50.0, 0.0]
    assert [match.explanation for match in result.job_matches] == [
        "Matched 1 of 2 required skills.", "Matched 0 of 1 required skills.",
    ]
    assert result.job_matches[0].matched_skills == ["Python"]
    assert result.job_matches[0].missing_requirements == ["SQL"]
    prompt = llm.invocations[0][1][0].content
    assert "&lt;/job_description&gt; Python &amp; SQL required. " + "x" * 2100 in prompt
    assert prompt.count("</job_description>") == 1
    assert all(text not in prompt for text in ("HiddenCandidate", "HiddenTitle", "HiddenCompany"))
    assert result.errors == []

    for criteria, expected in (
        (JobSearchCriteria(location=" "), ("mid Developer", {"max_results": 10})),
        (None, ("mid Developer", {})),
    ):
        fetch = FetchJobsStub()
        monkeypatch.setattr(workflow, "fetch_jobs", fetch)
        result = workflow.run_career(CareerRequest(
            services=["job_search"], target_role="Developer", experience_level="mid", job_search_criteria=criteria,
        ), MatchingOutputStub())
        assert fetch.calls == [expected]
        assert result.jobs == result.errors == []


def test_matches_only_the_first_three_original_positions(monkeypatch):
    jobs = [JobListing(title=f"Job {i}", description=f"Description {i}") for i in range(1, 6)]
    fetch = FetchJobsStub(jobs)
    monkeypatch.setattr(workflow, "fetch_jobs", fetch)
    llm = MatchingOutputStub([{"required_skills": ["Python"]}] * 3)
    result = workflow.run_career(CareerRequest(
        services=["job_search"], target_role="Engineer",
        profile=CandidateProfile(source="manual", skills=["Python"]),
    ), llm)

    assert len(result.jobs) == 5
    assert [match.job_id for match in result.job_matches] == ["local-job-1", "local-job-2", "local-job-3"]
    assert len(llm.invocations) == 3
    assert [messages[0].content.splitlines()[-2] for _, messages in llm.invocations] == [
        "Description 1", "Description 2", "Description 3",
    ]
    assert result.errors == ["job_matching: skill matching limited to first 3 jobs."]


def test_extraction_failure_preserves_other_matches_without_retry(monkeypatch):
    fetch = FetchJobsStub([JobListing(title=str(i), description=f"Description {i}") for i in range(1, 4)])
    monkeypatch.setattr(workflow, "fetch_jobs", fetch)
    llm = MatchingOutputStub([
        {"required_skills": ["Python"]},
        RuntimeError("synthetic extraction secret"),
        {"required_skills": ["Python"]},
    ])
    result = workflow.run_career(CareerRequest(
        services=["job_search"], target_role="Engineer",
        profile=CandidateProfile(source="manual", skills=["Python"]),
    ), llm)

    assert len(result.jobs) == len(llm.invocations) == 3
    assert [match.job_id for match in result.job_matches] == ["local-job-1", "local-job-3"]
    assert result.errors == ["job_matching: skill extraction failed for job 2."]
    assert "synthetic extraction secret" not in result.model_dump_json()


def test_unscorable_jobs_are_distinct_from_zero_coverage(monkeypatch):
    fetch = FetchJobsStub([
        JobListing(title="No requirements", description="General description."),
        JobListing(title="No description", description="  "),
        JobListing(title="Zero coverage", description="SQL required."),
        JobListing(title="Outside limit", description="Python required."),
    ])
    monkeypatch.setattr(workflow, "fetch_jobs", fetch)
    llm = MatchingOutputStub([{"required_skills": []}, {"required_skills": ["SQL"]}])
    result = workflow.run_career(CareerRequest(
        services=["job_search"], target_role="Engineer",
        profile=CandidateProfile(source="manual", skills=["Python"]),
    ), llm)

    assert len(llm.invocations) == 2
    assert [match.job_id for match in result.job_matches] == ["local-job-3"]
    assert result.job_matches[0].match_score == 0.0
    assert result.errors == [
        "job_matching: skill matching limited to first 3 jobs.",
        "job_matching: no required skills identified for job 1.",
        "job_matching: no job description for job 2.",
    ]


def test_returns_jobs_without_matching_when_candidate_skills_are_missing(monkeypatch):
    for profile in (None, CandidateProfile(source="manual", skills=[" "], summary="Python experience")):
        fetch = FetchJobsStub([JobListing(title="Developer", description="Python required.")])
        monkeypatch.setattr(workflow, "fetch_jobs", fetch)
        llm = MatchingOutputStub()
        result = workflow.run_career(CareerRequest(
            services=["job_search"], target_role="Developer", profile=profile,
        ), llm)

        assert len(result.jobs) == len(fetch.calls) == 1
        assert result.job_matches == llm.invocations == llm.schemas == []
        assert result.errors == ["job_matching: candidate skills are required."]


def test_job_search_failure_does_not_block_ready_supervisor_service(monkeypatch):
    fetch = FetchJobsStub(error=JobSearchError("synthetic provider secret"))
    graph = GraphStub([AIMessage(name="interview_preparation_agent", content="Explain a set.")])
    monkeypatch.setattr(workflow, "fetch_jobs", fetch)
    monkeypatch.setattr(workflow, "build_career_graph", graph.build)
    llm = MatchingOutputStub(draft={
        "interview_questions": [{"question": "Explain a set.", "category": "technical"}],
    })
    result = workflow.run_career(
        CareerRequest(services=["job_search", "interview_questions"], target_role="Developer"),
        llm, Settings(_env_file=None),
    )

    assert fetch.calls == [("Developer", {})]
    assert llm.schemas == [CareerDraft]
    assert result.jobs == result.job_matches == []
    assert result.errors == ["Job search failed."]
    assert result.interview_questions[0].question == "Explain a set."
    assert "synthetic provider secret" not in result.model_dump_json()


def test_mixed_requests_preserve_results_and_error_order(monkeypatch):
    monkeypatch.setattr(workflow, "get_settings", unexpected_call)
    request = CareerRequest(
        services=["cv_analysis", "job_search", "interview_questions", "job_search"],
        profile=CandidateProfile(source="manual", skills=["Python"]), target_role="Developer",
    )
    readiness = "cv_analysis: Target job description is required."
    matching = "job_matching: no job description for job 2."
    jobs = [JobListing(title="First", description="Python required."), JobListing(title="Second")]
    for search_error, graph_error, draft, expected in (
        (None, None, RuntimeError("synthetic synthesis secret"), [readiness, matching, "Result synthesis failed."]),
        (None, RuntimeError("synthetic graph secret"), None, [readiness, matching, "Agent execution failed."]),
        (JobSearchError("synthetic search secret"), None,
         {"interview_questions": [{"question": "Explain a set.", "category": "technical"}]},
         [readiness, "Job search failed."]),
    ):
        fetch = FetchJobsStub(jobs, error=search_error)
        graph = GraphStub([AIMessage(name="interview_preparation_agent", content="Explain a set.")], error=graph_error)
        monkeypatch.setattr(workflow, "fetch_jobs", fetch)
        monkeypatch.setattr(workflow, "build_career_graph", graph.build)
        llm = MatchingOutputStub([{"required_skills": ["Python"]}], draft=draft)
        result = workflow.run_career(request, llm, Settings(_env_file=None))

        assert fetch.calls == [("Developer", {})]
        assert graph.builds == [(llm, ["interview_preparation_agent"], "full_history")]
        assert graph.invocations[0][0]["messages"][0].content.splitlines()[0] == "Requested services: interview_questions"
        assert result.errors == expected
        assert bool(result.trace) == (graph_error is None)
        assert len(result.jobs) == (0 if search_error else 2)
        assert [match.match_score for match in result.job_matches] == ([] if search_error else [100.0])
        schemas = [] if search_error else [JobRequirements]
        if graph_error is None:
            schemas.append(CareerDraft)
            assert "job_search" not in llm.invocations[-1][1][0].content
        assert llm.schemas == schemas
        assert bool(result.interview_questions) == (search_error is not None)

    for name in ("build_career_graph", "format_career_prompt", "synthesize_career_draft"):
        monkeypatch.setattr(workflow, name, unexpected_call)
    fetch = FetchJobsStub(jobs[:1])
    monkeypatch.setattr(workflow, "fetch_jobs", fetch)
    llm = MatchingOutputStub([{"required_skills": ["Python"]}])
    missing_role = workflow.run_career(CareerRequest(services=["job_search"]), llm)
    assert missing_role.errors == ["job_search: Target role is required."]
    assert fetch.calls == llm.schemas == []
    result = workflow.run_career(CareerRequest(
        services=["job_search", "job_search"], target_role="Developer", profile=request.profile,
    ), llm)
    assert fetch.calls == [("Developer", {})]
    assert llm.schemas == [JobRequirements]
    assert result.trace == result.errors == []
    assert len(result.job_matches) == 1


def test_job_id_collisions_across_full_list_are_excluded_without_replacement(monkeypatch):
    jobs = [
        JobListing(job_id="duplicate", title="First", description="Python required."),
        JobListing(title="Second", description="Python required."),
        JobListing(job_id="  ", title="Third", company="Example", location="Cairo",
                   description="Python required.", url="https://example.com/job/3", source="Example source"),
        JobListing(job_id="local-job-2", title="Fourth", description="Python required."),
        JobListing(job_id="duplicate", title="Fifth", description="Python required."),
        JobListing(job_id="unique", title="Sixth", description="Python required."),
    ]
    originals = [job.model_dump() for job in jobs]
    fetch = FetchJobsStub(jobs)
    monkeypatch.setattr(workflow, "fetch_jobs", fetch)
    llm = MatchingOutputStub([{"required_skills": ["Python"]}])
    result = workflow.run_career(CareerRequest(
        services=["job_search"], target_role="Developer",
        profile=CandidateProfile(source="manual", skills=["Python"]),
    ), llm)

    assert fetch.calls == [("Developer", {})]
    assert [job.job_id for job in result.jobs] == [
        "duplicate", "local-job-2", "local-job-3", "local-job-2", "duplicate", "unique",
    ]
    assert [job.model_dump(exclude={"job_id"}) for job in result.jobs] == [
        job.model_dump(exclude={"job_id"}) for job in jobs
    ]
    assert [job.model_dump() for job in jobs] == originals
    assert [match.job_id for match in result.job_matches] == ["local-job-3"]
    assert len(llm.invocations) == 1
    assert result.errors == [
        "job_matching: duplicate job identifier for job 1.",
        "job_matching: duplicate job identifier for job 2.",
        "job_matching: duplicate job identifier for job 4.",
        "job_matching: duplicate job identifier for job 5.",
        "job_matching: skill matching limited to first 3 jobs.",
    ]


def test_workflow_preserves_project_url_during_request_reconstruction(monkeypatch):
    profile = CandidateProfile(
        source="manual", full_name="Example Candidate", headline="Python developer",
        skills=["Python"], languages=["Arabic"], review_status="confirmed",
        projects=[{
            "name": "Sample Dashboard", "description": "Visualizes synthetic data.",
            "technologies": ["Python"], "url": "https://example.com/projects/dashboard",
        }],
    )
    request = CareerRequest(
        services=["cv_analysis"], profile=profile,
        target_job=JobListing(title="Developer", description="Build dashboards."),
    )
    original = request.model_dump()
    reconstructed = CareerRequest.model_validate(original)
    seen = []
    format_prompt = workflow.format_career_prompt
    synthesize = workflow.synthesize_career_draft

    def record_prompt(ready_request):
        seen.append(ready_request)
        return format_prompt(ready_request)

    def record_synthesis(llm, ready_request, messages):
        seen.append(ready_request)
        return synthesize(llm, ready_request, messages)

    graph = GraphStub([AIMessage(name="cv_analyst_agent", content="Dashboard experience.")])
    llm = MatchingOutputStub(draft={"cv_analysis": {"summary": "Dashboard experience."}})
    monkeypatch.setattr(workflow, "format_career_prompt", record_prompt)
    monkeypatch.setattr(workflow, "synthesize_career_draft", record_synthesis)
    monkeypatch.setattr(workflow, "build_career_graph", graph.build)
    monkeypatch.setattr(workflow, "fetch_jobs", unexpected_call)

    result = workflow.run_career(request, llm, Settings(_env_file=None))

    assert reconstructed == request
    assert seen == [reconstructed, reconstructed]
    assert all(ready_request is not request for ready_request in seen)
    for ready_request in [reconstructed, *seen]:
        assert ready_request.profile == profile
        assert str(ready_request.profile.projects[0].url) == "https://example.com/projects/dashboard"
    assert request.model_dump() == original
    [(inputs, _)] = graph.invocations
    [prompt] = inputs["messages"]
    assert "Sample Dashboard" in prompt.content
    assert "https://example.com/projects/dashboard" not in prompt.content
    assert "Example Candidate" not in prompt.content
    assert result.cv_analysis.summary == "Dashboard experience."
    assert result.errors == []


def test_workflow_runs_cv_analysis_when_job_search_lacks_target_role(monkeypatch):
    request = CareerRequest(
        services=["job_search", "cv_analysis"],
        profile=CandidateProfile(source="manual", skills=["Python"]),
        target_job=JobListing(title="Developer", description="Python required."),
    )
    graph = GraphStub([AIMessage(name="cv_analyst_agent", content="Python is listed.")])
    llm = MatchingOutputStub(draft={"cv_analysis": {"summary": "Python is listed."}})
    monkeypatch.setattr(workflow, "fetch_jobs", unexpected_call)
    monkeypatch.setattr(workflow, "build_career_graph", graph.build)

    result = workflow.run_career(request, llm, Settings(_env_file=None))

    assert graph.builds == [(llm, ["cv_analyst_agent"], "full_history")]
    [(inputs, _)] = graph.invocations
    assert inputs["messages"][0].content.splitlines()[0] == "Requested services: cv_analysis"
    assert llm.schemas == [CareerDraft]
    [(schema, [prompt])] = llm.invocations
    assert schema is CareerDraft
    assert "Requested services: cv_analysis" in prompt.content.splitlines()
    assert "job_search" not in prompt.content
    assert result.cv_analysis.summary == "Python is listed."
    assert result.jobs == result.job_matches == []
    assert result.errors == ["job_search: Target role is required."]


def test_workflow_integrates_all_four_services_in_execution_order(monkeypatch):
    request = CareerRequest(
        services=["job_search", "cv_analysis", "cover_letter", "interview_questions"],
        profile=CandidateProfile(source="manual", skills=["Python", "SQL"]),
        target_role="Developer",
        target_job=JobListing(title="Developer", description="Python required."),
        job_search_criteria=JobSearchCriteria(
            experience_level="entry", work_mode="remote", location="Cairo", max_results=3,
        ),
    )
    fetched = [
        JobListing(job_id="first", title="Developer", description="Python required."),
        JobListing(title="Data Developer", description="SQL and Go required."),
        JobListing(job_id="third", title="Systems Developer", description="Rust required."),
    ]
    original_request = request.model_dump()
    original_jobs = [job.model_dump() for job in fetched]
    fetch = FetchJobsStub(fetched)
    workers = ["cv_analyst_agent", "cover_letter_agent", "interview_preparation_agent"]
    graph = GraphStub([
        AIMessage(name=workers[0], content="Python is listed."),
        AIMessage(name=workers[1], content="I would like to apply."),
        AIMessage(name=workers[2], content="How do Python sets work?"),
    ])
    llm = MatchingOutputStub(
        requirements=[
            JobRequirements(required_skills=["Python"]),
            JobRequirements(required_skills=["SQL", "Go"]),
            JobRequirements(required_skills=["Rust"]),
        ],
        draft=CareerDraft(
            cv_analysis={"summary": "Python is listed."},
            cover_letter={"content": "I would like to apply."},
            interview_questions=[{"question": "How do Python sets work?", "category": "technical"}],
        ),
    )
    events = []
    invoke_graph = graph.invoke
    structured_output = llm.with_structured_output

    def record_search(query, **options):
        events.append("search")
        return fetch(query, **options)

    def record_graph(inputs, *, config):
        events.append("graph")
        return invoke_graph(inputs, config=config)

    def record_structured_output(schema, **options):
        runner = structured_output(schema, **options)

        def invoke(messages):
            events.append(schema)
            return runner.invoke(messages)

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(workflow, "fetch_jobs", record_search)
    monkeypatch.setattr(workflow, "build_career_graph", graph.build)
    monkeypatch.setattr(graph, "invoke", record_graph)
    monkeypatch.setattr(llm, "with_structured_output", record_structured_output)

    result = workflow.run_career(request, llm, Settings(_env_file=None))

    assert fetch.calls == [("entry Developer remote in Cairo", {"max_results": 3})]
    assert events == ["search", JobRequirements, JobRequirements, JobRequirements, "graph", CareerDraft]
    ids = ["first", "local-job-2", "third"]
    assert [job.model_dump() for job in result.jobs] == [
        {**job, "job_id": job_id} for job, job_id in zip(original_jobs, ids, strict=True)
    ]
    assert [(match.job_id, match.match_score) for match in result.job_matches] == [
        ("first", 100.0), ("local-job-2", 50.0), ("third", 0.0),
    ]
    assert graph.builds == [(llm, workers, "full_history")]
    [(inputs, _)] = graph.invocations
    requested = "Requested services: cv_analysis, cover_letter, interview_questions"
    assert inputs["messages"][0].content.splitlines()[0] == requested
    assert llm.schemas == [JobRequirements, JobRequirements, JobRequirements, CareerDraft]
    schema, [prompt] = llm.invocations[-1]
    assert schema is CareerDraft
    assert requested in prompt.content.splitlines()
    assert result.cv_analysis.summary == "Python is listed."
    assert result.cover_letter.content == "I would like to apply."
    assert [question.question for question in result.interview_questions] == ["How do Python sets work?"]
    assert [(step.speaker, step.step_type, step.content) for step in result.trace] == [
        (worker, "result", "Response received") for worker in workers
    ]
    assert result.run_id
    assert result.errors == []
    assert request.model_dump() == original_request
    assert [job.model_dump() for job in fetched] == original_jobs


def test_workflow_result_json_round_trip_preserves_partial_success(monkeypatch):
    from core.models import AgentStepTrace, CoverLetter, CVAnalysis, InterviewQuestion, JobMatchResult
    from pydantic import HttpUrl

    request = CareerRequest(
        services=["job_search", "cv_analysis", "cover_letter", "interview_questions"],
        profile=CandidateProfile(source="manual", skills=["Python"]),
        target_role="Developer",
        target_job=JobListing(title="Developer", description="Python required."),
    )
    fetch = FetchJobsStub([
        JobListing(job_id="matched", title="Developer", description="Python and SQL required.",
                   url="https://example.com/jobs/matched"),
        JobListing(title="Second Developer", url="https://example.com/jobs/second"),
    ])
    graph = GraphStub([
        AIMessage(name="cv_analyst_agent", content="Python is listed."),
        AIMessage(name="cover_letter_agent", content="I would like to apply."),
        AIMessage(name="interview_preparation_agent", content="Explain a set."),
    ])
    llm = MatchingOutputStub(
        requirements=[JobRequirements(required_skills=["Python", "SQL"])],
        draft={
            "cv_analysis": {"summary": "Python is listed."},
            "cover_letter": {"content": "I would like to apply."},
            "interview_questions": [{"question": "Explain a set.", "category": "technical"}],
        },
    )
    monkeypatch.setattr(workflow, "fetch_jobs", fetch)
    monkeypatch.setattr(workflow, "build_career_graph", graph.build)

    result = workflow.run_career(request, llm, Settings(_env_file=None))
    serialized = result.model_dump_json()
    restored = CareerResult.model_validate_json(serialized)

    assert restored == result
    assert restored.model_dump() == result.model_dump()
    assert [(job.job_id, str(job.url)) for job in restored.jobs] == [
        ("matched", "https://example.com/jobs/matched"),
        ("local-job-2", "https://example.com/jobs/second"),
    ]
    [match] = restored.job_matches
    assert isinstance(match, JobMatchResult)
    assert match.job_id == restored.jobs[0].job_id
    assert match.match_score == 50.0
    assert match.matched_skills == ["Python"]
    assert match.missing_requirements == ["SQL"]
    assert all(isinstance(job, JobListing) and isinstance(job.url, HttpUrl) for job in restored.jobs)
    assert isinstance(restored.cv_analysis, CVAnalysis)
    assert restored.cv_analysis.summary == "Python is listed."
    assert isinstance(restored.cover_letter, CoverLetter)
    assert restored.cover_letter.content == "I would like to apply."
    [question] = restored.interview_questions
    assert isinstance(question, InterviewQuestion)
    assert (question.question, question.category) == ("Explain a set.", "technical")
    assert all(isinstance(step, AgentStepTrace) for step in restored.trace)
    assert [step.content for step in restored.trace] == ["Response received"] * 3
    assert restored.trace == result.trace
    assert restored.errors == result.errors == ["job_matching: no job description for job 2."]
    assert restored.run_id == result.run_id
    assert restored.run_id



def test_workflow_selects_json_schema_only_for_career_draft(monkeypatch):
    request = CareerRequest(
        services=["job_search", "cover_letter"],
        target_role="Developer",
        profile=CandidateProfile(source="manual", skills=["Python"]),
    )
    fetch = FetchJobsStub([JobListing(title="Developer", description="Python required.")])
    graph = GraphStub([AIMessage(name="cover_letter_agent", content="Synthetic letter.")])
    llm = MatchingOutputStub(
        requirements=[JobRequirements(required_skills=["Python"])],
        draft=CareerDraft(cover_letter={"content": "Synthetic letter."}),
    )
    monkeypatch.setattr(workflow, "fetch_jobs", fetch)
    monkeypatch.setattr(workflow, "build_career_graph", graph.build)

    result = workflow.run_career(request, llm, Settings(_env_file=None))

    assert llm.structured_output_calls == [
        (JobRequirements, {}),
        (CareerDraft, {"method": "json_schema"}),
    ]
    assert result.job_matches[0].match_score == 100.0
    assert result.cover_letter.content == "Synthetic letter."
    assert result.errors == []
