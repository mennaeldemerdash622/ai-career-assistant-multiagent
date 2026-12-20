import json
import runpy
from pathlib import Path

import httpx
import pytest

from core.models import JobListing
from infra import job_search
from infra.job_search import JobSearchError, fetch_jobs

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def block_live_http(monkeypatch):
    def reject_request(*args, **kwargs):
        pytest.fail("Live HTTP is forbidden in job search tests.")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reject_request)
    monkeypatch.setenv("JSEARCH_API_KEY", "fake-test-key")


@pytest.mark.parametrize("fixture", ["jsearch_software_engineer.json", "jsearch_ai_engineer.json"])
def test_maps_reduced_provider_fixtures(fixture):
    payload = json.loads((FIXTURES / fixture).read_text(encoding="utf-8"))
    originals = payload["data"]["jobs"]
    # These additional records are synthetic variations, not provider captures.
    sparse = {"job_title": "Synthetic", "job_id": 123, "employer_name": None,
              "job_apply_link": "not a URL"}
    originals.extend([sparse, {}, {"job_title": "  "}, {"job_title": None}, 42])
    with httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=payload)
    )) as client:
        jobs = fetch_jobs("engineer", client=client)

    assert len(jobs) == len(originals) - 4
    assert all(isinstance(job, JobListing) for job in jobs)
    for job, raw in zip(jobs[:-1], originals[:-5]):
        assert job == JobListing(
            job_id=raw["job_id"], title=raw["job_title"], company=raw["employer_name"],
            location=raw["job_location"], description=raw["job_description"],
            url=raw["job_apply_link"], source=raw["job_publisher"],
        )
    assert jobs[-1] == JobListing(title="Synthetic")
    assert any(len(job.description or "") > 2000 for job in jobs)


def test_request_and_result_limits():
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={
            "status": "OK", "data": {"jobs": [{"job_title": "First"}, {"job_title": "Second"}]}
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert [job.title for job in fetch_jobs("AI Engineer", "EG", 1, client=client)] == ["First"]
        assert len(requests) == 1
        request = requests[0]
        assert request.method == "GET"
        assert str(request.url.copy_with(query=None)) == "https://jsearch.p.rapidapi.com/search-v2"
        assert dict(request.url.params) == {
            "query": "AI Engineer", "country": "eg", "num_pages": "1", "date_posted": "all",
        }
        assert request.headers["x-rapidapi-host"] == "jsearch.p.rapidapi.com"
        assert request.headers["x-rapidapi-key"] == "fake-test-key"
        assert set(request.extensions["timeout"].values()) == {15.0}
        assert len(fetch_jobs("AI Engineer", max_results=20, client=client)) == 2
        assert len(requests) == 2

        for args, message in (
            ((" ", "eg", 10), "Search query must not be empty."),
            (("AI", "éG", 10), "Country must be a two-letter country code."),
            (("AI", "eg", 50), "max_results must be an integer between 1 and 20."),
            (("AI", "eg", True), "max_results must be an integer between 1 and 20."),
        ):
            with pytest.raises(JobSearchError) as exc:
                fetch_jobs(*args, client=client)
            assert str(exc.value) == message
        assert len(requests) == 2


def test_missing_api_key(monkeypatch):
    from agents.tools import search_jobs

    monkeypatch.delenv("JSEARCH_API_KEY")
    assert callable(runpy.run_path(job_search.__file__)["fetch_jobs"])
    message = "JSearch API key is not configured."
    for key in (None, "  "):
        if key is not None:
            monkeypatch.setenv("JSEARCH_API_KEY", key)
        with pytest.raises(job_search.JobSearchError) as exc:
            job_search.fetch_jobs("AI")
        assert str(exc.value) == message
        assert json.loads(search_jobs.invoke({"query": "AI"})) == {
            "status": "error", "count": 0, "jobs": [], "error": message,
        }


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (401, "JSearch authentication or authorization failed. Check the API key and subscription."),
        (429, "JSearch request limit reached. Try again later or check your API quota."),
        (302, "JSearch returned an unsuccessful HTTP response."),
        ("timeout", "JSearch request timed out. Please try again later."),
        ("network", "Unable to connect to JSearch. Please try again later."),
        ("json", "JSearch returned an invalid response."),
        ("shape", "JSearch returned an invalid response."),
        ("status", "JSearch reported an unsuccessful search."),
    ],
)
def test_http_and_response_failures(monkeypatch, failure, message):
    from agents import tools

    calls = []

    def respond(request):
        calls.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("synthetic timeout")
        if failure == "network":
            raise httpx.ConnectError("synthetic connection error")
        if isinstance(failure, int):
            return httpx.Response(failure, headers={"location": "/unexpected-redirect"})
        if failure == "json":
            return httpx.Response(200, content=b"{invalid")
        if failure == "shape":
            return httpx.Response(200, json={"status": "OK", "data": {"jobs": {}}})
        return httpx.Response(200, json={"status": "ERROR", "data": {"jobs": []}})

    with httpx.Client(transport=httpx.MockTransport(respond), follow_redirects=True) as client:
        with pytest.raises(job_search.JobSearchError) as exc:
            job_search.fetch_jobs("AI", client=client)
        assert str(exc.value) == message
        assert len(calls) == 1
        monkeypatch.setattr(
            tools, "fetch_jobs", lambda **kwargs: job_search.fetch_jobs(**kwargs, client=client)
        )
        assert json.loads(tools.search_jobs.invoke({"query": "AI"})) == {
            "status": "error", "count": 0, "jobs": [], "error": message,
        }
        assert len(calls) == 2


@pytest.mark.parametrize("key", ["fake\u201dkey", "fake\x01key"], ids=["non-ascii", "control-character"])
def test_invalid_api_key_is_rejected_before_http(monkeypatch, key):
    from agents import tools

    def reject_request(request):
        pytest.fail("An invalid API key must be rejected before HTTP.")

    monkeypatch.setenv("JSEARCH_API_KEY", key)
    message = "JSearch API key contains invalid characters."
    with httpx.Client(transport=httpx.MockTransport(reject_request)) as client:
        with pytest.raises(JobSearchError) as exc:
            fetch_jobs("AI", client=client)
        assert str(exc.value) == message
        monkeypatch.setattr(tools, "fetch_jobs", lambda **kwargs: fetch_jobs(**kwargs, client=client))
        assert json.loads(tools.search_jobs.invoke({"query": "AI"})) == {
            "status": "error", "count": 0, "jobs": [], "error": message,
        }


def test_invalid_request_url_is_reported_safely(monkeypatch):
    from agents import tools

    def reject_url(request):
        raise httpx.InvalidURL("synthetic URL error")

    message = "JSearch request URL is invalid."
    with httpx.Client(transport=httpx.MockTransport(reject_url)) as client:
        with pytest.raises(JobSearchError) as exc:
            fetch_jobs("AI", client=client)
        assert str(exc.value) == message
        monkeypatch.setattr(tools, "fetch_jobs", lambda **kwargs: fetch_jobs(**kwargs, client=client))
        assert json.loads(tools.search_jobs.invoke({"query": "AI"})) == {
            "status": "error", "count": 0, "jobs": [], "error": message,
        }
