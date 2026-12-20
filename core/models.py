from typing import Literal, Self
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ValidationInfo,
    field_validator,
    model_validator,
)

from core.validators import is_partial_date_before, normalize_partial_date


class WorkExperience(BaseModel):
    """Represent a single work experience entry."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    job_title: str = Field(min_length=1, max_length=150, strict=True)
    company: str | None = Field(default=None, max_length=150, strict=True)
    location: str | None = Field(default=None, max_length=150, strict=True)
    employment_type: Literal[
        "full_time",
        "part_time",
        "internship",
        "freelance",
        "contract",
        "volunteer",
        "other",
    ] | None = None
    start_date: str | None = None
    end_date: str | None = None
    is_current: bool | None = Field(default=None, strict=True)

    responsibilities: list[str] = Field(default_factory=list, max_length=30)
    achievements: list[str] = Field(default_factory=list, max_length=30)
    technologies: list[str] = Field(default_factory=list, max_length=50)

    @field_validator("job_title", mode="before")
    @classmethod
    def clean_job_title(cls, value: object) -> str:
        """Strip the title and reject blank or non-string input."""
        if not isinstance(value, str):
            raise ValueError("job_title must be a string")
        title = value.strip()
        if not title:
            raise ValueError("job_title cannot be blank")
        return title

    @field_validator("company", "location", mode="before")
    @classmethod
    def clean_optional_text(cls, value: object) -> object:
        """Normalize blank text while leaving type validation to Pydantic."""
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def clean_date(cls, value: object) -> str | None:
        """Validate a year or year-month and preserve its precision."""
        return normalize_partial_date(value)

    @field_validator("responsibilities", "achievements", "technologies", mode="before")
    @classmethod
    def clean_list_items(cls, value: object, info: ValidationInfo) -> list[str]:
        """Check raw size, then clean and validate each supplied item."""
        field_name = info.field_name
        is_technology_list = field_name == "technologies"
        max_items, max_characters = (50, 100) if is_technology_list else (30, 1000)
        if not isinstance(value, list):
            raise ValueError(f"{field_name} must be a list")
        if len(value) > max_items:
            raise ValueError(f"{field_name} must contain at most {max_items} items")

        cleaned_items: list[str] = []
        for index, item in enumerate(value):
            if not isinstance(item, str):
                raise ValueError(f"{field_name}[{index}] must be a string")
            cleaned_item = item.strip()
            if len(cleaned_item) > max_characters:
                raise ValueError(
                    f"{field_name}[{index}] must be at most {max_characters} characters"
                )
            if cleaned_item:
                cleaned_items.append(cleaned_item)
        return cleaned_items

    @field_validator("technologies", mode="after")
    @classmethod
    def deduplicate_technologies(cls, value: list[str]) -> list[str]:
        """Keep the first spelling of each case-insensitive technology name."""
        seen: set[str] = set()
        unique_items: list[str] = []
        for item in value:
            key = item.casefold()
            if key not in seen:
                seen.add(key)
                unique_items.append(item)
        return unique_items

    @model_validator(mode="after")
    def validate_dates_and_status(self) -> Self:
        """Check that dates and current employment status agree."""
        if self.is_current is True and self.end_date is not None:
            raise ValueError("end_date must be omitted when is_current is True")
        if self.start_date is not None and self.end_date is not None:
            if is_partial_date_before(candidate=self.end_date, reference=self.start_date):
                raise ValueError("end_date cannot be earlier than start_date")
        return self


class Education(BaseModel):
    """Represent an educational qualification or experience."""

    model_config = ConfigDict(extra="forbid")

    institution: str | None = Field(default=None, max_length=200, strict=True)
    degree: str | None = Field(default=None, max_length=150, strict=True)
    field_of_study: str | None = Field(default=None, max_length=150, strict=True)
    location: str | None = Field(default=None, max_length=150, strict=True)
    start_date: str | None = None
    end_date: str | None = None
    expected_graduation_date: str | None = None
    is_current: bool | None = Field(default=None, strict=True)
    grade: str | None = Field(default=None, max_length=50, strict=True)
    description: str | None = Field(default=None, max_length=2000, strict=True)

    @field_validator(
        "institution", "degree", "field_of_study", "location", "grade", "description",
        mode="before",
    )
    @classmethod
    def clean_optional_text(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("start_date", "end_date", "expected_graduation_date", mode="before")
    @classmethod
    def clean_date(cls, value: object) -> str | None:
        return normalize_partial_date(value)

    @model_validator(mode="after")
    def validate_education(self) -> Self:
        if self.institution is None and self.degree is None and self.field_of_study is None:
            raise ValueError("at least one of institution, degree, or field_of_study must be provided")
        if self.is_current is True and self.end_date is not None:
            raise ValueError("end_date must be omitted when is_current is True")
        return self


class Project(BaseModel):
    """Represent an academic, personal, or professional project."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    technologies: list[str] = Field(default_factory=list)
    url: HttpUrl | None = None


class CandidateProfile(BaseModel):
    """Combine candidate information from a CV or manual entry."""

    model_config = ConfigDict(extra="forbid")

    full_name: str | None = None
    headline: str | None = None
    location: str | None = None
    summary: str | None = None
    skills: list[str] = Field(default_factory=list)
    experience: list[WorkExperience] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    source: Literal["cv_upload", "manual", "mixed"]
    review_status: Literal["pending", "confirmed"] = "pending"


class JobSearchCriteria(BaseModel):
    """Represent filters and limits for job discovery."""

    model_config = ConfigDict(extra="forbid")

    location: str | None = None
    work_mode: Literal["remote", "hybrid", "onsite"] | None = None
    experience_level: Literal["internship", "entry", "mid", "senior"] | None = None
    max_results: int = Field(default=10, ge=1, le=20)


class JobListing(BaseModel):
    """Represent a job listing from an API or manual entry."""

    model_config = ConfigDict(extra="forbid")

    job_id: str | None = None
    title: str
    company: str | None = None
    location: str | None = None
    description: str | None = None
    url: HttpUrl | None = None
    source: str | None = None


class CareerRequest(BaseModel):
    """Describe the services and context requested by the user."""

    model_config = ConfigDict(extra="forbid")

    profile: CandidateProfile | None = None
    services: list[Literal["job_search", "cv_analysis", "cover_letter", "interview_questions"]] = (
        Field(min_length=1)
    )
    target_role: str | None = None
    experience_level: Literal["internship", "entry", "mid", "senior"] | None = None
    job_search_criteria: JobSearchCriteria | None = None
    target_job: JobListing | None = None


class JobMatchResult(BaseModel):
    """Describe a job match using a score, evidence, and explanation."""

    model_config = ConfigDict(extra="forbid")

    job_id: str | None = None
    match_score: float = Field(ge=0, le=100)
    matched_skills: list[str] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list)
    explanation: str


class CVAnalysis(BaseModel):
    """Summarize CV strengths, weaknesses, and improvement opportunities."""

    model_config = ConfigDict(extra="forbid")

    summary: str
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    skills_not_mentioned: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)

    @field_validator("strengths", "weaknesses", "skills_not_mentioned", "suggestions", mode="before")
    @classmethod
    def normalize_none_to_empty_list(cls, value: object) -> object:
        return [] if value is None else value


class CoverLetter(BaseModel):
    """Hold generated cover-letter text and optional job context."""

    model_config = ConfigDict(extra="forbid")

    content: str
    target_role: str | None = None
    company: str | None = None


class InterviewQuestion(BaseModel):
    """Represent one generated interview question."""

    model_config = ConfigDict(extra="forbid")

    question: str
    category: Literal["technical", "behavioral"]


class AgentStepTrace(BaseModel):
    """Record an observable execution event or concise outcome."""

    model_config = ConfigDict(extra="forbid")

    speaker: str
    step_type: Literal["action", "observation", "result", "error"]
    content: str


class CareerResult(BaseModel):
    """Aggregate the structured outputs and observable events for one run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(
        default_factory=lambda: str(uuid4())
    )
    jobs: list[JobListing] = Field(default_factory=list)
    job_matches: list[JobMatchResult] = Field(default_factory=list)
    cv_analysis: CVAnalysis | None = None
    cover_letter: CoverLetter | None = None
    interview_questions: list[InterviewQuestion] = Field(default_factory=list)
    trace: list[AgentStepTrace] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
