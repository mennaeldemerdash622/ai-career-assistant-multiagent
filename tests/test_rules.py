import pytest

from core.models import CandidateProfile, CareerRequest, JobListing
from core.rules import check_service_requirements, compute_match_metrics


def test_compute_match_metrics_partial_match():
    candidate_skills = ["Python", "SQL"]
    required_skills = ["Python", "SQL", "Docker", "FastAPI"]
    assert compute_match_metrics(candidate_skills, required_skills) == {
        "matched_skills": ["Python", "SQL"],
        "missing_requirements": ["Docker", "FastAPI"],
        "match_score": 50.0,
        "required_count": 4,
    }


def test_compute_match_metrics_normalization():
    candidate_skills = [" PYTHON ", "sql", "python", "Git", "  "]
    required_skills = [" Python ", "SQL", "Docker", "python", "  ", "docker"]
    assert compute_match_metrics(candidate_skills, required_skills) == {
        "matched_skills": ["Python", "SQL"],
        "missing_requirements": ["Docker"],
        "match_score": pytest.approx(2 / 3 * 100),
        "required_count": 3,
    }


def test_compute_match_metrics_no_match():
    candidate_skills = ["Java", "Git"]
    required_skills = ["Python", "SQL"]
    assert compute_match_metrics(candidate_skills, required_skills) == {
        "matched_skills": [],
        "missing_requirements": ["Python", "SQL"],
        "match_score": 0.0,
        "required_count": 2,
    }


def test_compute_match_metrics_no_required_skills():
    candidate_skills = ["Python", "SQL"]
    expected = {
        "matched_skills": [],
        "missing_requirements": [],
        "match_score": None,
        "required_count": 0,
    }
    assert compute_match_metrics(candidate_skills, ["", "  "]) == expected
    assert compute_match_metrics(candidate_skills, []) == expected


def test_check_service_requirements_all_ready():
    request = CareerRequest(
        services=["job_search", "cv_analysis", "cover_letter", "interview_questions"],
        profile=CandidateProfile(source="manual", skills=["Python", "SQL"]),
        target_role="AI Engineer",
        target_job=JobListing(
            title="AI Engineer",
            description="Experience with Python is required.",
        ),
    )
    assert check_service_requirements(request) == {"ready": True, "missing": {}}


def test_check_service_requirements_all_missing():
    request = CareerRequest(
        services=["job_search", "cv_analysis", "cover_letter", "interview_questions"],
    )
    assert check_service_requirements(request) == {
        "ready": False,
        "missing": {
            "job_search": ["Target role is required."],
            "cv_analysis": [
                "Candidate profile is required.",
                "Target job description is required.",
            ],
            "cover_letter": [
                "Candidate profile is required.",
                "Target role or target job title is required.",
            ],
            "interview_questions": ["Target role or target job title is required."],
        },
    }


def test_check_service_requirements_job_title_fallback():
    request = CareerRequest(
        services=["cover_letter", "interview_questions"],
        profile=CandidateProfile(source="manual"),
        target_job=JobListing(title="AI Engineer"),
    )
    assert check_service_requirements(request) == {"ready": True, "missing": {}}

    request = CareerRequest(
        services=["job_search"],
        target_job=JobListing(title="AI Engineer"),
    )
    assert check_service_requirements(request) == {
        "ready": False,
        "missing": {"job_search": ["Target role is required."]},
    }


def test_check_service_requirements_mixed_readiness():
    request = CareerRequest(
        services=["job_search", "cv_analysis", "cover_letter", "interview_questions"],
        profile=CandidateProfile(source="manual"),
        target_role="  ",
        target_job=JobListing(title="AI Engineer", description="  "),
    )
    assert check_service_requirements(request) == {
        "ready": False,
        "missing": {
            "job_search": ["Target role is required."],
            "cv_analysis": ["Target job description is required."],
        },
    }

    request = CareerRequest(
        services=["interview_questions"],
        target_role="",
        target_job=JobListing(title="  "),
    )
    assert check_service_requirements(request) == {
        "ready": False,
        "missing": {
            "interview_questions": ["Target role or target job title is required."],
        },
    }
