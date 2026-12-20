"""Validate local sample cases and reject obvious sensitive-data patterns."""

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from core.models import CareerRequest
from core.rules import check_service_requirements


_SAMPLES = Path(__file__).resolve().parents[1] / "data" / "sample_cases"
_CREDENTIAL_KEY = re.compile(
    r"(?:^|_)(?:api_?key|secret_?key|access_?token|auth_?token|refresh_?token|"
    r"client_?secret|private_?key|password|credentials?|authorization)(?:_|$)",
    re.IGNORECASE,
)
_CREDENTIAL_VALUE = re.compile(r"\b(?:sk-|gsk_)[A-Za-z0-9_-]+", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_URL = re.compile(r"""(?i)(?:[a-z][a-z0-9+.-]*://|(?<!:)//|\bwww\.)[^\s<>"']+""")
_PLACEHOLDER_HOSTS = {"example.com", "example.org", "www.example.com", "www.example.org"}


def _check_obvious_sensitive_patterns(value):
    """Check obvious patterns only. Passing cannot establish synthetic provenance."""
    if isinstance(value, dict):
        for key, item in value.items():
            normalized_key = re.sub(r"[^a-zA-Z0-9]+", "_", key)
            assert not _CREDENTIAL_KEY.search(normalized_key), "Credential-like key"
            _check_obvious_sensitive_patterns(key)
            _check_obvious_sensitive_patterns(item)
    elif isinstance(value, list):
        for item in value:
            _check_obvious_sensitive_patterns(item)
    elif isinstance(value, str):
        assert not _CREDENTIAL_VALUE.search(value), "Credential-like value"
        assert not _EMAIL.search(value), "Email address"
        for match in _URL.finditer(value):
            url = match.group().rstrip(".,;:!?)")
            if url.lower().startswith("www."):
                url = f"https://{url}"
            parsed = urlsplit(url)
            assert (
                parsed.scheme.lower() in {"", "http", "https"}
                and parsed.hostname in _PLACEHOLDER_HOSTS
                and parsed.username is None
                and parsed.password is None
            ), "Non-placeholder URL"


@pytest.mark.parametrize(
    ("filename", "service", "ready"),
    [
        ("cv_analysis.json", "cv_analysis", True),
        ("cover_letter.json", "cover_letter", True),
        ("interview_questions.json", "interview_questions", True),
        ("job_search.json", "job_search", True),
        ("missing_requirements.json", "job_search", False),
    ],
)
def test_sample_matches_its_service_and_readiness(filename, service, ready):
    data = json.loads((_SAMPLES / filename).read_text(encoding="utf-8"))
    _check_obvious_sensitive_patterns(data)
    request = CareerRequest.model_validate(data)

    assert request.services == [service]
    expected_missing = {} if ready else {service: ["Target role is required."]}
    assert check_service_requirements(request) == {"ready": ready, "missing": expected_missing}
    if not ready:
        assert "target_role" not in data


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        ({"profile": {"api_key": "placeholder"}}, "Credential-like key"),
        (["sk-synthetic-placeholder"], "Credential-like value"),
        (["gsk_synthetic_placeholder"], "Credential-like value"),
        (["synthetic@example.org"], "Email address"),
        (["https://example.com.invalid/project"], "Non-placeholder URL"),
    ],
)
def test_safety_checks_reject_obvious_sensitive_patterns(data, reason):
    with pytest.raises(AssertionError, match=reason):
        _check_obvious_sensitive_patterns(data)


def test_safety_checks_accept_placeholder_urls():
    _check_obvious_sensitive_patterns({
        "projects": [{"url": "https://example.com/project"}, {"url": "https://example.org/demo"}],
    })
