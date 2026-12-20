import json

import httpx
import pytest

from agents import tools
from agents.tools import calculate_skill_match, search_jobs
from core.models import JobListing
from infra.job_search import fetch_jobs


def test_calculate_skill_match():
    result = calculate_skill_match.invoke(
        {
            "candidate_skills": ["Python", "SQL"],
            "required_skills": [
                "Python",
                "SQL",
                "Docker",
                "FastAPI",
            ],
        }
    )

    assert isinstance(result, str)

    assert json.loads(result) == {
        "matched_skills": ["Python", "SQL"],
        "missing_requirements": ["Docker", "FastAPI"],
        "match_score": 50.0,
        "required_count": 4,
    }


def test_calculate_skill_match_no_required_skills():
    result = calculate_skill_match.invoke(
        {
            "candidate_skills": ["Python", "SQL"],
            "required_skills": [],
        }
    )

    assert isinstance(result, str)

    assert json.loads(result) == {
        "matched_skills": [],
        "missing_requirements": [],
        "match_score": None,
        "required_count": 0,
    }


@pytest.fixture
def no_live_search_http(monkeypatch):
    def reject_request(*args, **kwargs):
        pytest.fail("Live HTTP is forbidden in search tool tests.")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reject_request)
    monkeypatch.setenv("JSEARCH_API_KEY", "fake-test-key")


def test_search_jobs_truncates_only_output(monkeypatch, no_live_search_http):
    descriptions = ["x" * 2001, "y" * 2000, "short", None]
    listings = [JobListing(title="Synthetic job", description=text) for text in descriptions]
    monkeypatch.setattr(tools, "fetch_jobs", lambda **kwargs: listings)

    result = json.loads(search_jobs.invoke({"query": "AI"}))
    assert [job["description"] for job in result["jobs"]] == [
        "x" * 2000, "y" * 2000, "short", None,
    ]
    assert [job["description_truncated"] for job in result["jobs"]] == [
        True, False, False, False,
    ]
    assert [listing.description for listing in listings] == descriptions


def test_search_jobs_output_contract(monkeypatch, no_live_search_http):
    calls = []
    listing = JobListing(title="AI Engineer", url="https://example.com/jobs/1")
    listings = [listing]

    def fake_fetch(**kwargs):
        calls.append(kwargs)
        return listings

    monkeypatch.setattr(tools, "fetch_jobs", fake_fetch)
    inputs = {"query": "AI Engineer in Egypt", "country": "eg", "max_results": 3}
    result = search_jobs.invoke(inputs)
    assert isinstance(result, str)
    assert calls == [inputs]
    assert json.loads(result) == {
        "status": "success", "count": 1, "jobs": [{
            "job_id": None, "title": "AI Engineer", "company": None, "location": None,
            "description": None, "url": "https://example.com/jobs/1", "source": None,
            "description_truncated": False,
        }], "error": None,
    }

    listings.clear()
    assert json.loads(search_jobs.invoke(inputs)) == {
        "status": "success", "count": 0, "jobs": [], "error": None,
    }
    assert calls == [inputs, inputs]

    monkeypatch.setattr(tools, "fetch_jobs", fetch_jobs)
    assert json.loads(search_jobs.invoke({**inputs, "max_results": 50})) == {
        "status": "error", "count": 0, "jobs": [],
        "error": "max_results must be an integer between 1 and 20.",
    }
