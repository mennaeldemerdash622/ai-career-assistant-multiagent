import ast
import sys
from pathlib import Path

import pytest

from core.validators import is_partial_date_before, normalize_partial_date


TYPE_ERROR = "date must be a YYYY or YYYY-MM string or an integer year"
FORMAT_ERROR = "date must use YYYY or YYYY-MM with a month from 01 to 12"
YEAR_RANGE_ERROR = "date year must be between 1900 and 2100"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        (" \t", None),
        (" 2025-06 ", "2025-06"),
        (2025, "2025"),
        ("2025", "2025"),
        ("2025-06", "2025-06"),
        ("1900", "1900"),
        ("2100", "2100"),
        ("1900-01", "1900-01"),
        ("2100-12", "2100-12"),
        ("2025-01", "2025-01"),
        ("2025-12", "2025-12"),
        ("2099-10", "2099-10"),
    ],
    ids=[
        "none", "empty", "whitespace-only", "trim", "integer-year", "year",
        "year-month", "min-year", "max-year", "min-year-month", "max-year-month",
        "first-month", "last-month", "future",
    ],
)
def test_normalization_preserves_precision_and_is_idempotent(value, expected):
    normalized = normalize_partial_date(value)
    assert normalized == expected
    assert normalize_partial_date(normalized) == normalized


@pytest.mark.parametrize("value", [True, False, 2025.5, 2025.0, [2025], {"year": 2025}, b"2025"])
def test_unsupported_types_raise_exact_error(value):
    with pytest.raises(ValueError) as exc:
        normalize_partial_date(value)
    assert str(exc.value) == TYPE_ERROR


@pytest.mark.parametrize(
    "value",
    ["garbage", "Present", "2025-00", "2025-13", "2025-6", "2025-06-15", "06-2025", "٢٠٢٥"],
)
def test_invalid_formats_raise_exact_error(value):
    with pytest.raises(ValueError) as exc:
        normalize_partial_date(value)
    assert str(exc.value) == FORMAT_ERROR


@pytest.mark.parametrize("value", ["1899", "2101", "1899-12", "2101-01", 1899, 2101])
def test_out_of_range_years_raise_exact_error(value):
    with pytest.raises(ValueError) as exc:
        normalize_partial_date(value)
    assert str(exc.value) == YEAR_RANGE_ERROR


@pytest.mark.parametrize(
    ("value", "message"),
    [("1899-13", FORMAT_ERROR), ("1899-12", YEAR_RANGE_ERROR)],
    ids=["invalid-month-before-invalid-year", "valid-month-reaches-year-check"],
)
def test_format_is_checked_before_year_range(value, message):
    with pytest.raises(ValueError) as exc:
        normalize_partial_date(value)
    assert str(exc.value) == message


@pytest.mark.parametrize("value", [0, 999, 12345, -2025])
def test_integers_with_invalid_date_shape_raise_format_error(value):
    with pytest.raises(ValueError) as exc:
        normalize_partial_date(value)
    assert str(exc.value) == FORMAT_ERROR


def test_shared_validator_only_imports_standard_library_modules():
    source_path = Path(__file__).resolve().parents[1] / "core" / "validators.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"Relative import on line {node.lineno} is not allowed"
            assert node.module is not None, f"Missing import module on line {node.lineno}"
            modules = [node.module]
        else:
            continue

        for module in modules:
            root = module.split(".", 1)[0]
            assert root in sys.stdlib_module_names, (
                f"Import {module!r} on line {node.lineno} is not from the standard library"
            )


@pytest.mark.parametrize(
    ("candidate", "reference", "expected"),
    [
        ("2024", "2025", True),
        ("2025", "2024", False),
        ("2025", "2025", False),
        ("2025-03", "2025-08", True),
        ("2025-08", "2025-03", False),
        ("2025-06", "2025-06", False),
        ("2024-12", "2025-01", True),
        ("2025-01", "2024-12", False),
        ("2025", "2025-06", False),
        ("2025-06", "2025", False),
        ("2025-01", "2025", False),
        ("2025", "2025-12", False),
        ("2024", "2025-01", True),
        ("2024-12", "2025", True),
        ("2025", "2024-12", False),
        ("2025-01", "2024", False),
        ("1900", "2100", True),
        ("2100", "1900", False),
        ("1900-01", "1900-12", True),
        ("2100-12", "2100-01", False),
        ("1900", "1900-01", False),
        ("2100-12", "2100", False),
    ],
    ids=[
        "earlier-year", "later-year", "same-year",
        "earlier-month", "later-month", "same-month",
        "december-before-january", "january-after-december",
        "year-vs-june", "june-vs-year", "january-vs-year", "year-vs-december",
        "earlier-year-vs-month", "earlier-month-vs-year",
        "later-year-vs-month", "later-month-vs-year",
        "min-vs-max-year", "max-vs-min-year",
        "min-year-first-vs-last-month", "max-year-last-vs-first-month",
        "min-year-vs-first-month", "last-month-vs-max-year",
    ],
)
def test_partial_date_comparison_at_common_precision(candidate, reference, expected):
    assert is_partial_date_before(
        candidate=candidate,
        reference=reference,
    ) is expected
    assert is_partial_date_before(candidate, candidate) is False
    assert is_partial_date_before(reference, reference) is False

    if expected:
        assert is_partial_date_before(reference, candidate) is False
