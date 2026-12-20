"""Provide deterministic matching and service readiness rules for future agents."""

from core.models import CareerRequest


def compute_match_metrics(
    candidate_skills: list[str],
    required_skills: list[str],
) -> dict:
    """Calculate required skill coverage using case-insensitive text matching.

    Matching does not use semantic similarity or resolve synonyms and abbreviations
    such as JS and JavaScript. A skill missing from a CV does not prove the
    candidate lacks it. The score measures required skill coverage only, not
    overall candidate suitability or the probability of being hired.
    """
    candidate_keys = {skill.casefold() for raw in candidate_skills if (skill := raw.strip())}
    required_labels: dict[str, str] = {}
    for raw in required_skills:
        skill = raw.strip()
        if skill:
            required_labels.setdefault(skill.casefold(), skill)

    matched_skills = []
    missing_requirements = []
    for key, label in required_labels.items():
        if key in candidate_keys:
            matched_skills.append(label)
        else:
            missing_requirements.append(label)

    required_count = len(required_labels)
    return {
        "matched_skills": matched_skills,
        "missing_requirements": missing_requirements,
        "match_score": len(matched_skills) / required_count * 100 if required_count else None,
        "required_count": required_count,
    }


def check_service_requirements(
    request: CareerRequest,
) -> dict:
    """Collect missing inputs for each service requested by the user."""
    job = request.target_job
    has_role = bool((request.target_role or "").strip())
    has_job_title = job is not None and bool(job.title.strip())
    has_job_description = job is not None and bool((job.description or "").strip())
    has_profile = request.profile is not None

    missing: dict[str, list[str]] = {}
    for service in request.services:
        reasons = []
        if service == "job_search" and not has_role:
            reasons.append("Target role is required.")
        if service in ("cv_analysis", "cover_letter") and not has_profile:
            reasons.append("Candidate profile is required.")
        if service == "cv_analysis" and not has_job_description:
            reasons.append("Target job description is required.")
        if service in ("cover_letter", "interview_questions") and not (has_role or has_job_title):
            reasons.append("Target role or target job title is required.")
        if reasons:
            missing[service] = reasons

    return {"ready": not missing, "missing": missing}
