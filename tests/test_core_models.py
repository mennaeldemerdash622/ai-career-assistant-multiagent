import pytest
from pydantic import ValidationError

from core.models import (
    AgentStepTrace,
    CandidateProfile,
    CareerRequest,
    CareerResult,
    CoverLetter,
    CVAnalysis,
    Education,
    InterviewQuestion,
    JobListing,
    JobMatchResult,
    JobSearchCriteria,
    Project,
    WorkExperience,
)


def test_education():
    instance = Education(
        institution="  Example University  ",
        degree=" BSc ",
        field_of_study=" Computing ",
        location=" ",
        start_date=2018,
        expected_graduation_date=" 2022-06 ",
        grade=" A ",
        description=" Foundations of computing ",
    )
    assert instance.institution == "Example University"
    assert instance.degree == "BSc"
    assert instance.field_of_study == "Computing"
    assert instance.location is None
    assert instance.grade == "A"
    assert instance.description == "Foundations of computing"
    assert instance.start_date == "2018"
    assert instance.expected_graduation_date == "2022-06"
    assert instance.is_current is None
    restored = Education.model_validate_json(instance.model_dump_json())
    assert restored == instance

    with pytest.raises(ValidationError) as exc:
        Education(institution=" ", degree="", field_of_study=None)
    assert "at least one of institution, degree, or field_of_study must be provided" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Education(degree="BSc", is_current=True, end_date="2022-06")
    assert "end_date must be omitted when is_current is True" in str(exc.value)


def test_project():
    instance = Project(
        name="Portfolio", technologies=["Python"], url="https://example.com/portfolio"
    )
    assert str(instance.url) == "https://example.com/portfolio"
    restored = Project.model_validate_json(instance.model_dump_json())
    assert restored == instance
    with pytest.raises(ValidationError, match="name"):
        Project()


def test_candidate_profile():
    instance = CandidateProfile(
        source="mixed",
        experience=[WorkExperience(job_title="Developer")],
        education=[Education(degree="BSc")],
        projects=[Project(name="Portfolio")],
    )
    restored = CandidateProfile.model_validate_json(instance.model_dump_json())
    assert restored == instance
    assert isinstance(restored.experience[0], WorkExperience)
    assert isinstance(restored.education[0], Education)
    assert isinstance(restored.projects[0], Project)
    with pytest.raises(ValidationError, match="source"):
        CandidateProfile(source="imported")


def test_job_search_criteria():
    instance = JobSearchCriteria(location="Cairo", work_mode="hybrid")
    assert instance.max_results == 10
    restored = JobSearchCriteria.model_validate_json(instance.model_dump_json())
    assert restored == instance
    for max_results in (0, 21):
        with pytest.raises(ValidationError, match="max_results"):
            JobSearchCriteria(max_results=max_results)


def test_job_listing():
    instance = JobListing(title="Python Developer")
    assert instance.job_id is None
    assert instance.description is None
    restored = JobListing.model_validate_json(instance.model_dump_json())
    assert restored == instance
    with pytest.raises(ValidationError, match="title"):
        JobListing()


def test_career_request():
    instance = CareerRequest(
        services=["job_search", "interview_questions"],
        target_role="Python Developer",
        job_search_criteria=JobSearchCriteria(experience_level="entry"),
    )
    restored = CareerRequest.model_validate_json(instance.model_dump_json())
    assert restored == instance
    with pytest.raises(ValidationError, match="services"):
        CareerRequest(services=[])
    with pytest.raises(ValidationError, match="services"):
        CareerRequest(services=["salary_prediction"])


def test_job_match_result():
    instance = JobMatchResult(match_score=75, explanation="Python experience matches.")
    assert instance.job_id is None
    restored = JobMatchResult.model_validate_json(instance.model_dump_json())
    assert restored == instance
    for match_score in (-1, 101):
        with pytest.raises(ValidationError, match="match_score"):
            JobMatchResult(match_score=match_score, explanation="Outside the allowed range.")


def test_cv_analysis():
    instance = CVAnalysis(
        summary="The CV describes Python projects.",
        strengths=["Project examples"],
        skills_not_mentioned=["SQL"],
    )
    restored = CVAnalysis.model_validate_json(instance.model_dump_json())
    assert restored == instance
    with pytest.raises(ValidationError, match="summary"):
        CVAnalysis()


def test_cover_letter():
    instance = CoverLetter(content="Dear hiring team, I am applying for the developer role.")
    restored = CoverLetter.model_validate_json(instance.model_dump_json())
    assert restored == instance
    with pytest.raises(ValidationError, match="content"):
        CoverLetter()


def test_interview_question():
    instance = InterviewQuestion(question="How do you handle exceptions?", category="technical")
    restored = InterviewQuestion.model_validate_json(instance.model_dump_json())
    assert restored == instance
    with pytest.raises(ValidationError, match="category"):
        InterviewQuestion(question="Tell me about your goals.", category="personal")


def test_agent_step_trace():
    instance = AgentStepTrace(
        speaker="job_search", step_type="observation", content="One listing was returned."
    )
    restored = AgentStepTrace.model_validate_json(instance.model_dump_json())
    assert restored == instance
    with pytest.raises(ValidationError, match="step_type"):
        AgentStepTrace(speaker="job_search", step_type="warning", content="No listings.")


def test_career_result():
    instance = CareerResult(
        jobs=[JobListing(title="Python Developer")],
        job_matches=[JobMatchResult(match_score=75, explanation="Python experience matches.")],
        cv_analysis=CVAnalysis(summary="The CV describes Python projects."),
        cover_letter=CoverLetter(content="Dear hiring team,"),
        interview_questions=[
            InterviewQuestion(question="How do you handle exceptions?", category="technical")
        ],
        trace=[AgentStepTrace(speaker="job_search", step_type="result", content="One listing.")],
    )
    restored = CareerResult.model_validate_json(instance.model_dump_json())
    assert restored == instance
    assert isinstance(restored.jobs[0], JobListing)
    assert isinstance(restored.job_matches[0], JobMatchResult)
    assert isinstance(restored.cv_analysis, CVAnalysis)
    assert isinstance(restored.cover_letter, CoverLetter)
    assert isinstance(restored.interview_questions[0], InterviewQuestion)
    assert isinstance(restored.trace[0], AgentStepTrace)
    with pytest.raises(ValidationError, match=r"jobs\.0\.title"):
        CareerResult(jobs=[{"company": "Example"}])

    first = CareerResult()
    second = CareerResult()
    assert first.run_id != second.run_id
    assert first.cv_analysis is second.cv_analysis is None
    assert first.cover_letter is second.cover_letter is None
    for field in ("jobs", "job_matches", "interview_questions", "trace", "errors"):
        first_list = getattr(first, field)
        second_list = getattr(second, field)
        assert first_list == second_list == []
        assert first_list is not second_list
