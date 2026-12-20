import pytest
from pydantic import ValidationError

from core.models import WorkExperience


def test_minimal_experience():
    assert WorkExperience(job_title="AI Engineer").model_dump() == {
        "job_title": "AI Engineer",
        "company": None,
        "location": None,
        "employment_type": None,
        "start_date": None,
        "end_date": None,
        "is_current": None,
        "responsibilities": [],
        "achievements": [],
        "technologies": [],
    }


@pytest.mark.parametrize("field", ["job_title", "company", "location"])
@pytest.mark.parametrize(
    ("raw", "expected"),
    [("Engineer", "Engineer"), ("  Engineer\t", "Engineer"), (" " + "x" * 150, "x" * 150)],
    ids=["plain", "trimmed", "max-length-after-trim"],
)
def test_text_fields_normalize(field, raw, expected):
    data = {"job_title": "Engineer", field: raw}
    assert getattr(WorkExperience(**data), field) == expected


@pytest.mark.parametrize("field", ["company", "location"])
@pytest.mark.parametrize("raw", ["", " \t", None])
def test_optional_text_blank_or_none(field, raw):
    assert getattr(WorkExperience(job_title="Engineer", **{field: raw}), field) is None


@pytest.mark.parametrize(
    "value", ["full_time", "part_time", "internship", "freelance", "contract", "volunteer", "other"]
)
def test_employment_types(value):
    assert WorkExperience(job_title="Engineer", employment_type=value).employment_type == value


def test_job_title_required():
    with pytest.raises(ValidationError) as exc:
        WorkExperience()
    assert exc.value.errors()[0]["loc"] == ("job_title",)
    assert exc.value.errors()[0]["type"] == "missing"


@pytest.mark.parametrize("value", ["", " \t"])
def test_blank_job_title(value):
    with pytest.raises(ValidationError, match="job_title cannot be blank"):
        WorkExperience(job_title=value)


@pytest.mark.parametrize("field", ["job_title", "company", "location"])
@pytest.mark.parametrize("value", [123, b"Engineer", [], "x" * 151], ids=["int", "bytes", "list", "too-long"])
def test_invalid_text(field, value):
    with pytest.raises(ValidationError) as exc:
        WorkExperience(**{"job_title": "Engineer", field: value})
    assert exc.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    [("employment_type", "temporary", "literal_error"), ("unexpected", True, "extra_forbidden")],
)
def test_invalid_employment_type_and_extra_fields(field, value, error_type):
    with pytest.raises(ValidationError) as exc:
        WorkExperience(job_title="Engineer", **{field: value})
    assert exc.value.errors()[0]["loc"] == (field,)
    assert exc.value.errors()[0]["type"] == error_type


@pytest.mark.parametrize("field", ["start_date", "end_date"])
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2025", "2025"), ("2025-06", "2025-06"), (2025, "2025"),
        (" 2025-06 ", "2025-06"), (None, None), ("", None), (" \t", None),
        ("1900", "1900"), ("2100", "2100"), ("2025-01", "2025-01"),
        ("2025-12", "2025-12"), ("2099-10", "2099-10"),
    ],
)
def test_dates_preserve_precision(field, value, expected):
    assert getattr(WorkExperience(job_title="Engineer", **{field: value}), field) == expected


@pytest.mark.parametrize("field", ["start_date", "end_date"])
@pytest.mark.parametrize(
    "value",
    [
        "garbage", "Present", "2025-00", "2025-13", "2025-6", "2025-06-15",
        "06-2025", "1899", "2101", True, False, 2025.5, 2025.0, [2025], {"year": 2025},
    ],
)
def test_invalid_dates(field, value):
    with pytest.raises(ValidationError) as exc:
        WorkExperience(job_title="Engineer", **{field: value})
    assert exc.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(
    ("start", "end", "current"),
    [
        ("2025-06", "2025", None), ("2025", "2025-03", None),
        ("2025-01", "2026-01", None), ("2025-06", "2025-06", None),
        (None, None, True), ("2026-10", None, True), ("2027-01", None, None),
        (None, "2025", None), (None, None, False), ("2024", "2025", None),
        ("2020", "2022", False),
        ("2020-01", "2022-06", False),
    ],
)
def test_valid_date_and_status_combinations(start, end, current):
    model = WorkExperience(job_title="Engineer", start_date=start, end_date=end, is_current=current)
    assert (model.start_date, model.end_date) == (start, end)
    assert model.is_current is current


@pytest.mark.parametrize(
    ("start", "end", "current", "message"),
    [
        ("2026-01", "2025-01", None, "end_date cannot be earlier"),
        ("2025-08", "2025-03", None, "end_date cannot be earlier"),
        ("2026", "2025-12", None, "end_date cannot be earlier"),
        (None, "2026-01", True, "end_date must be omitted"),
        (None, "2026", True, "end_date must be omitted"),
    ],
)
def test_invalid_date_and_status_combinations(start, end, current, message):
    with pytest.raises(ValidationError, match=message) as exc:
        WorkExperience(job_title="Engineer", start_date=start, end_date=end, is_current=current)
    assert exc.value.errors()[0]["loc"] == ()


@pytest.mark.parametrize("value", [True, False, None])
def test_current_accepts_only_boolean_or_none(value):
    assert WorkExperience(job_title="Engineer", is_current=value).is_current is value


@pytest.mark.parametrize("value", ["yes", "no", "true", "false", 1, 0, 1.0, 0.0])
def test_current_rejects_coercion(value):
    with pytest.raises(ValidationError) as exc:
        WorkExperience(job_title="Engineer", is_current=value)
    assert exc.value.errors()[0]["loc"] == ("is_current",)
    assert exc.value.errors()[0]["type"] == "bool_type"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (["Python", " python ", "SQL", "PYTHON", "", "Docker", "docker"], ["Python", "SQL", "Docker"]),
        ([], []),
        ([" \t", "Straße", "STRASSE", "JS", "JavaScript"], ["Straße", "JS", "JavaScript"]),
    ],
    ids=["agreed-example", "empty", "unicode-and-distinct-names"],
)
def test_technology_normalization(raw, expected):
    assert WorkExperience(job_title="Engineer", technologies=raw).technologies == expected


@pytest.mark.parametrize("raw", [[f"Tech {index}" for index in range(50)], ["x" * 100]], ids=["50-items", "100-characters"])
def test_technology_boundaries(raw):
    assert WorkExperience(job_title="Engineer", technologies=raw).technologies == raw


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ([f"Tech {index}" for index in range(51)], "at most 50 items"),
        (["Python"] * 51, "at most 50 items"),
        (["x" * 101], "at most 100 characters"),
        (["ß" * 51, "s" * 102], "at most 100 characters"),
        ([123], "must be a string"),
        (("Python",), "must be a list"),
        ({"name": "Python"}, "must be a list"),
        (None, "must be a list"),
    ],
    ids=["51-unique", "51-duplicates", "101-characters", "overlong-casefold-duplicate",
         "non-string", "tuple", "dict", "none"],
)
def test_invalid_technologies(raw, message):
    with pytest.raises(ValidationError, match=message):
        WorkExperience(job_title="Engineer", technologies=raw)


@pytest.mark.parametrize("field", ["responsibilities", "achievements"])
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ([], []),
        ([" Build APIs ", "", " \t", "Write docs", "Build APIs"], ["Build APIs", "Write docs", "Build APIs"]),
        (["Task"] * 30, ["Task"] * 30),
        (["x" * 1000], ["x" * 1000]),
    ],
    ids=["empty", "trim-and-keep-duplicates", "30-items", "1000-characters"],
)
def test_descriptions_normalize(field, raw, expected):
    assert getattr(WorkExperience(job_title="Engineer", **{field: raw}), field) == expected


@pytest.mark.parametrize("field", ["responsibilities", "achievements"])
@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (["Task"] * 31, "at most 30 items"),
        ([""] * 30 + ["Task"], "at most 30 items"),
        (["x" * 1001], "at most 1000 characters"),
        ([1], "must be a string"),
        ([True], "must be a string"),
        ([b"Task"], "must be a string"),
        ([None], "must be a string"),
        (("Task",), "must be a list"),
        ({"task": "Task"}, "must be a list"),
        (None, "must be a list"),
    ],
    ids=["31-items", "31-with-blanks", "1001-characters", "int-item", "bool-item",
         "bytes-item", "none-item", "tuple", "dict", "none"],
)
def test_invalid_descriptions(field, raw, message):
    with pytest.raises(ValidationError, match=message) as exc:
        WorkExperience(job_title="Engineer", **{field: raw})
    assert exc.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize("field", ["responsibilities", "achievements", "technologies"])
def test_default_lists_are_independent(field):
    first = getattr(WorkExperience(job_title="First"), field)
    second = getattr(WorkExperience(job_title="Second"), field)
    assert first == second == []
    assert first is not second
    first.append("Example")
    assert second == []


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("job_title", "Developer", "Developer"), ("job_title", " Developer ", "Developer"),
        ("company", " ", None), ("location", "\t", None),
        ("start_date", "2025-06", "2025-06"), ("start_date", 2025, "2025"),
        ("technologies", [" Python ", "python", "", "SQL"], ["Python", "SQL"]),
        ("is_current", True, True),
    ],
)
def test_valid_assignment_normalizes(field, value, expected):
    model = WorkExperience(job_title="Engineer", company="Company", location="Cairo")
    setattr(model, field, value)
    assert getattr(model, field) == expected


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("job_title", ""), ("start_date", "garbage"), ("employment_type", "temporary"),
        ("is_current", "yes"), ("is_current", 1), ("technologies", ["Python"] * 51),
        ("technologies", [123]), ("unexpected", True),
    ],
    ids=["blank-title", "bad-date", "bad-type", "string-bool", "int-bool",
         "oversize-technologies", "bad-technology-item", "unknown-field"],
)
def test_invalid_field_assignment_preserves_state(field, value):
    model = WorkExperience(job_title="Engineer")
    previous = model.model_dump()
    with pytest.raises(ValidationError) as exc:
        setattr(model, field, value)
    assert exc.value.errors()[0]["loc"] == (field,)
    assert model.model_dump() == previous
    if field == "unexpected":
        assert not hasattr(model, field)


@pytest.mark.parametrize(
    ("initial", "end_date", "message"),
    [
        ({"is_current": True}, "2026-01", "end_date must be omitted"),
        ({"start_date": "2026-06"}, "2026-01", "end_date cannot be earlier"),
    ],
    ids=["current-job-with-end", "end-before-start"],
)
def test_failed_model_assignment_can_leave_invalid_state(initial, end_date, message):
    model = WorkExperience(job_title="Engineer", **initial)
    with pytest.raises(ValidationError, match=message) as exc:
        model.end_date = end_date
    assert exc.value.errors()[0]["loc"] == ()
    assert model.end_date == end_date
    for field, value in initial.items():
        assert getattr(model, field) == value


@pytest.mark.parametrize("operation", ["append", "extend", "replace"])
def test_in_place_list_mutation_bypasses_assignment_validation(operation):
    model = WorkExperience(job_title="Engineer", technologies=["Python"])
    if operation == "append":
        model.technologies.append(123)
    elif operation == "extend":
        model.technologies.extend([123])
    else:
        model.technologies[0] = 123
    assert model.technologies == ([123] if operation == "replace" else ["Python", 123])
