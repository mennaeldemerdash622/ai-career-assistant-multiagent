import re


def normalize_partial_date(value: object) -> str | None:
    """Normalize a YYYY or YYYY-MM string or an integer year.

    Return None for None or blank strings, and preserve precision for valid dates.
    Raise ValueError for unsupported types, invalid formats, or out-of-range years.
    """
    if value is None:
        return None
    if type(value) is int:
        date_text = str(value)
    elif isinstance(value, str):
        date_text = value.strip()
    else:
        raise ValueError("date must be a YYYY or YYYY-MM string or an integer year")

    if not date_text:
        return None
    match = re.fullmatch(r"([0-9]{4})(?:-(0[1-9]|1[0-2]))?", date_text)
    if match is None:
        raise ValueError("date must use YYYY or YYYY-MM with a month from 01 to 12")
    if not 1900 <= int(match.group(1)) <= 2100:
        raise ValueError("date year must be between 1900 and 2100")
    return date_text


def is_partial_date_before(
    candidate: str,
    reference: str,
) -> bool:
    """Compare the candidate date against the reference at their common precision.

    Both inputs must be normalized, validated YYYY or YYYY-MM strings.
    Return True if the candidate is definitely earlier at the minimum common
    precision. False means it is not definitely earlier and may not be later.
    This function does not normalize or validate inputs.
    """
    precision = min(len(candidate), len(reference))
    return candidate[:precision] < reference[:precision]
