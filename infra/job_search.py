"""Fetch and map one page of JSearch job listings."""

import os
import re
from contextlib import nullcontext

import httpx
from pydantic import HttpUrl, ValidationError

from core.models import JobListing

JSEARCH_HOST = "jsearch.p.rapidapi.com"
JSEARCH_ENDPOINT = f"https://{JSEARCH_HOST}/search-v2"


class JobSearchError(Exception):
    """Represent an expected job search failure with a user-safe message."""


def fetch_jobs(
    query: str,
    country: str = "eg",
    max_results: int = 10,
    *,
    client: httpx.Client | None = None,
) -> list[JobListing]:
    """Request one page and return canonical listings with full descriptions.

    Workflow callers that need complete descriptions should use this function
    directly as their single search path. An injected client stays caller-owned.
    """
    if not isinstance(query, str) or not query.strip():
        raise JobSearchError("Search query must not be empty.")
    if not isinstance(country, str) or re.fullmatch(r"[A-Za-z]{2}", country) is None:
        raise JobSearchError("Country must be a two-letter country code.")
    if type(max_results) is not int or not 1 <= max_results <= 20:
        raise JobSearchError("max_results must be an integer between 1 and 20.")

    api_key = (os.environ.get("JSEARCH_API_KEY") or "").strip()
    if not api_key:
        raise JobSearchError("JSearch API key is not configured.")
    if not api_key.isascii() or not api_key.isprintable():
        raise JobSearchError("JSearch API key contains invalid characters.")

    try:
        with (nullcontext(client) if client is not None else httpx.Client()) as http:
            response = http.get(
                JSEARCH_ENDPOINT,
                params={
                    "query": query,
                    "country": country.lower(),
                    "num_pages": 1,
                    "date_posted": "all",
                },
                headers={"x-rapidapi-host": JSEARCH_HOST, "x-rapidapi-key": api_key},
                timeout=15.0,
                follow_redirects=False,
            )
    except httpx.TimeoutException:
        raise JobSearchError("JSearch request timed out. Please try again later.") from None
    except httpx.InvalidURL:
        raise JobSearchError("JSearch request URL is invalid.") from None
    except httpx.RequestError:
        raise JobSearchError("Unable to connect to JSearch. Please try again later.") from None

    if response.status_code in (401, 403):
        raise JobSearchError(
            "JSearch authentication or authorization failed. Check the API key and subscription."
        )
    if response.status_code == 429:
        raise JobSearchError("JSearch request limit reached. Try again later or check your API quota.")
    if not response.is_success:
        raise JobSearchError("JSearch returned an unsuccessful HTTP response.")

    try:
        payload = response.json()
    except ValueError:
        raise JobSearchError("JSearch returned an invalid response.") from None
    if not isinstance(payload, dict):
        raise JobSearchError("JSearch returned an invalid response.")
    if payload.get("status") != "OK":
        raise JobSearchError("JSearch reported an unsuccessful search.")
    data = payload.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
        raise JobSearchError("JSearch returned an invalid response.")

    jobs = []
    for record in data["jobs"]:
        if not isinstance(record, dict):
            continue
        title = record.get("job_title")
        if not isinstance(title, str) or not title.strip():
            continue

        optional_text = {}
        for model_field, provider_field in (
            ("job_id", "job_id"),
            ("company", "employer_name"),
            ("location", "job_location"),
            ("description", "job_description"),
            ("source", "job_publisher"),
        ):
            value = record.get(provider_field)
            optional_text[model_field] = value if isinstance(value, str) else None
        url = None
        apply_link = record.get("job_apply_link")
        if isinstance(apply_link, str):
            try:
                url = HttpUrl(apply_link)
            except ValidationError:
                pass
        jobs.append(JobListing(title=title, url=url, **optional_text))

    return jobs[:max_results]
