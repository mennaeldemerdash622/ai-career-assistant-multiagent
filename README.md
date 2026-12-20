# AI Career Assistant

**From a candidate profile to practical next steps for a job application.**

A Python CLI that analyzes candidate profiles against job requirements, drafts cover letters, prepares interview questions, and discovers jobs with skill matching. Each bundled sample demonstrates one service.

![Python 3.13](https://img.shields.io/badge/Python-3.13-F28C28?style=flat-square&logo=python&logoColor=17120F) ![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-E7B84B?style=flat-square) ![LangChain](https://img.shields.io/badge/LangChain-Agents-17120F?style=flat-square) ![Groq](https://img.shields.io/badge/Groq-Inference-F28C28?style=flat-square) ![Pydantic](https://img.shields.io/badge/Pydantic-Validation-E7B84B?style=flat-square)

## Core Features

| Service | Description |
| --- | --- |
| CV Analysis | Analyze a structured candidate profile against a target job description and surface strengths, gaps, and suggestions. |
| Cover Letter | Generate a tailored cover letter from the candidate profile and target role or job context. |
| Interview Questions | Generate role-specific technical and behavioral interview questions. |
| Job Search | Discover jobs via JSearch and calculate skill coverage for up to the first three returned listings using extracted requirements. |

## System Architecture

```mermaid
graph TD
    CLI["CLI · main.py"] --> ORCH["Career workflow · workflow.py"]
    CLI --> SET["Settings and provider setup · infra"]
    SET --> GROQ["Groq chat model"]
    ORCH --> CORE["Pydantic contracts and readiness rules · core"]
    ORCH --> SUP["LangGraph Supervisor"]
    SUP --> CV["cv_analyst_agent"]
    SUP --> CL["cover_letter_agent"]
    SUP --> INT["interview_preparation_agent"]
    CV --> SUP
    CL --> SUP
    INT --> SUP
    SUP --> SYN["CareerDraft synthesis"]
    SUP -.-> GROQ
    CV -.-> GROQ
    CL -.-> GROQ
    INT -.-> GROQ
    SYN -.-> GROQ
    ORCH --> SEARCH["JSearch adapter · infra/job_search.py"]
    SEARCH --> API["JSearch API"]
    SEARCH --> MATCH["JobRequirements extraction and Python matching"]
    MATCH -.-> GROQ
    SYN --> OUT["CareerResult"]
    MATCH --> OUT
    ORCH --> ERR["Fixed workflow errors"]
    ERR --> OUT
    classDef dark fill:#17120F,stroke:#F28C28,color:#FFF4E5;
    classDef orange fill:#F28C28,stroke:#17120F,color:#17120F;
    classDef gold fill:#E7B84B,stroke:#17120F,color:#17120F;
    classDef warning fill:#D94A45,stroke:#17120F,color:#000000;
    class CLI,CORE,CV,CL,INT dark;
    class ORCH,SUP,OUT orange;
    class SET,GROQ,SYN,SEARCH,API,MATCH gold;
    class ERR warning;
```

- **CLI and core** load a fixed sample, check the Pydantic contract, and apply service readiness rules.
- **Workflow and agents** route ready services. The Supervisor delegates to the applicable workers and collects their handoff history. Synthesis uses `json_schema` and local Pydantic validation for `CareerDraft`.
- **Infrastructure and matching** configure Groq and fetch a page of jobs. Job search runs directly through the workflow. Groq extracts required skills for eligible listings, and Python calculates coverage. The separate `job_matching_agent` and the `search_jobs` tool are outside this CLI workflow path.

## Workflow

```mermaid
graph LR
    IN["Input"] --> VALID["Validation"]
    VALID --> READY["Readiness"]
    READY --> RUN["Workflow"]
    RUN --> OUT["Results"]
    classDef dark fill:#17120F,stroke:#F28C28,color:#FFF4E5;
    classDef orange fill:#F28C28,stroke:#17120F,color:#17120F;
    classDef gold fill:#E7B84B,stroke:#17120F,color:#17120F;
    class IN,OUT dark;
    class VALID,READY gold;
    class RUN orange;
```

**Schema validation** checks the shape and types of the JSON request. **Readiness validation** checks whether that request has the information its service needs. Results can include successful outputs and fixed service errors together.

## Technology Stack

| Area | Technology |
| --- | --- |
| Runtime and CLI | Python 3.13, `argparse` |
| Data contracts and settings | Pydantic, Pydantic Settings, `python-dotenv` |
| Agent orchestration | LangChain, LangGraph, `langgraph-supervisor` |
| Providers | Groq via `langchain-groq`, JSearch via HTTPX |
| Tests | pytest, stubs, synthetic fixtures |

## Project Structure

```text
agents/              Supervisor, workers, and agent tools
core/                Data models, validation, and business rules
infra/               Settings, Groq factory, and JSearch adapter
data/sample_cases/    Five synthetic CLI inputs
scripts/             Opt-in smoke tests and diagnostics
tests/               Offline tests and fixtures
workflow.py          Career service orchestration
main.py              CLI entry point
requirements.txt     Pinned runtime dependencies
requirements-dev.txt Runtime pins plus test dependencies
```

## Installation

**Verified target: Windows and Python 3.13.** From the project root, make sure `python --version` reports Python 3.13. For a fresh checkout, create and activate a virtual environment in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

For a runtime-only install, use `python -m pip install -r requirements.txt`. Linux wheel availability was checked for Python 3.13 and `manylinux2014_x86_64`. See [Docker](#docker) for the Linux execution results.

## Environment Configuration

If you do not already have a local `.env`, copy the template, then fill in the settings locally. `.gitignore` excludes the real `.env`.

```powershell
Copy-Item .env.example .env
```

| Variable | Purpose or default |
| --- | --- |
| `GROQ_API_KEY`, `GROQ_MODEL` | Required for ready CLI runs. The model used in the recorded smoke tests was `openai/gpt-oss-120b`. |
| `JSEARCH_API_KEY` | Separate credential required for `job_search`. |
| `TEMPERATURE`, `MAX_RETRIES`, `MAX_AGENT_STEPS` | Defaults in the template are `0.0`, `2`, and `12` respectively. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Keep tracing `false` for the CLI. The API key is optional and the project label defaults to `ai-career-assistant`. |
| `APP_ENV` | `local` by default. `production` is also accepted by the settings schema. |

The CLI loads `.env` once with `override=False`, so existing process environment variables take precedence.

## CLI Usage

```powershell
python main.py --help
python main.py --case cv_analysis
python main.py --case cover_letter
python main.py --case interview_questions
python main.py --case job_search
python main.py --case missing_requirements
```

`--case` accepts the five predefined names. Default output includes result counts, trace-event count, and fixed workflow errors. Add `--show-content` to display available generated CV analysis, cover-letter text, or interview questions.

| Command or case | API usage with valid configuration |
| --- | --- |
| `--help` | No API request |
| `missing_requirements` | No LLM or JSearch request |
| `cv_analysis` | Calls Groq |
| `cover_letter` | Calls Groq |
| `interview_questions` | Calls Groq |
| `job_search` | Calls JSearch and uses Groq for eligible skill-extraction requests |

**Exit codes**

- `0` means `--help` was displayed successfully or the workflow returned a result. A workflow result can contain service errors.
- `1` means a handled input, validation, readiness, configuration, or initialization failure.

**CLI warnings and tracing restriction**

For cover-letter or multi-service requests:

> Warning: This request may exceed the Groq free-tier token-per-minute limit.

For a ready job search request:

> Warning: Job search requires JSEARCH_API_KEY and consumes the monthly JSearch request quota. It also adds Groq extraction requests.

If tracing is enabled:

> Disable LangSmith tracing before running this CLI.

## Docker

From the project root, use Docker in Linux container mode. Verification ran on a Windows host with Docker Client and Server 28.5.2, the `desktop-linux` context, and a Linux/amd64 engine. Host Python was **3.13.17** and container Python was **3.13.18**.

```powershell
docker build -t ai-career-assistant .
docker run --rm --env-file .env ai-career-assistant --case interview_questions
```

Configure valid environment variables before running a live case. Docker passes `.env` at runtime. The build excludes the real `.env` and copies only the application and its sample cases. Live LLM cases can consume Groq API quota, and `job_search` also requires JSearch credentials and quota.

| Case | Docker verification status |
| --- | --- |
| `missing_requirements` | Verified. Exit code `1` with `job_search: Target role is required.`. The readiness check stops before provider initialization. |
| `interview_questions` | Verified once. Exit code `0`, 12 questions, and workflow errors `[]`. |
| `cover_letter` | Successful live execution generated a cover letter. |
| `cv_analysis` | One live execution produced structured analysis. Another returned `Result synthesis failed.`. |
| `job_search` | The observed run returned zero jobs and zero matches. The cause was not confirmed. |

The live interview run took approximately **8.143 seconds** in one observed execution. This is a single timing observation. **Token usage: NOT MEASURED. Provider HTTP status: NOT OBSERVED. Exact request count: NOT MEASURED.** The result establishes integration for that case. Repeated-run reliability remains unverified.

The verified image built successfully and was approximately **65 MB**. All **44 runtime pins** matched, and `pip check` passed. The image contained **45 Python packages**, including `pip 26.2.2` from the base image. `pytest` and `colorama` were absent.

The Dockerfile uses the mutable tag `python:3.13-slim`, the base image's default user, and its supplied pip version. The verified build resolved the base image to `sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534`.

A separate clean clone from GitHub reproduced the development install and the full offline regression suite. A fresh Linux/amd64 Docker build from that clone passed `pip check` and reproduced the expected offline readiness failure for `missing_requirements`.

## Sample Cases

All five inputs are synthetic JSON files in [`data/sample_cases/`](data/sample_cases/).

| Case | Demonstrates |
| --- | --- |
| `cv_analysis` | A profile and target job description for comparison. |
| `cover_letter` | A profile and a fictional Junior AI Engineer opening. |
| `interview_questions` | An entry-level target role with a synthetic skills profile. |
| `job_search` | A target role, candidate skills, and filters for up to three results. |
| `missing_requirements` | Valid request JSON with `job_search` and no `target_role`. It passes the schema because the field is optional there, then fails readiness because job search requires it. |

## Testing

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests/ -q -p no:cacheprovider
```

**Latest verified baseline: 394 passed, 7 known warnings.** The warnings are the existing LangGraph deprecation warnings emitted by `langgraph-supervisor`. Offline tests use stubs and synthetic data. They cover deterministic behavior and selected graph paths under controlled inputs. Real Supervisor behavior can vary across runs.

## Verification Status

### Tested Successfully

| Capability | Evidence |
| --- | --- |
| Offline regression | 394 passed with 7 known warnings. |
| Interview questions | A successful live Docker CLI execution generated 12 questions with no workflow errors. |
| Cover letter | A successful live Docker execution generated a cover letter. Earlier attempts included an HTTP 400 with `tool_use_failed` and a local synthesis failure after an HTTP 200 using `json_schema`. |
| Windows installation | Clean runtime-only and development installs passed `pip check`. The development install also passed the regression suite. |
| Runtime pins and Linux wheels | All 44 runtime dependencies are pinned and had compatible wheels for Python 3.13 and `manylinux2014_x86_64`. |
| Docker build and dependencies | Image built on Linux/amd64, all 44 runtime pins matched, and `pip check` passed. |
| Clean GitHub clone and rebuild | Fresh development environment, offline regression, Docker build, and offline Docker readiness check succeeded. |

### Partially Tested

| Capability | Observed result |
| --- | --- |
| Standalone CV analysis | One live Docker run produced structured output with no workflow errors. A subsequent run returned `Result synthesis failed.`. Repeated-run reliability is unverified. |
| Job Search | The observed run returned zero jobs and zero matches. The available output did not establish the cause. Live retrieval of usable listings and subsequent skill matching remain unverified. |

### Not Yet Verified

| Capability | Current status |
| --- | --- |
| Multi-service live execution | A complete combined live run has not been verified. A prior four-service attempt did not complete. HTTP 429 remains a possible free-tier limitation. |
| Repeated Docker reliability | The observed single-service runs do not establish repeatability. |
| Exact Docker token consumption | Not measured. |

`Result synthesis failed.` is the fixed error when synthesis raises an exception. The null-list fix handles explicit `null` on approved list fields. Malformed JSON, unexpected fields, and invalid types can still produce synthesis failures. Their real-world frequency is unknown. A successful individual execution is evidence of integration for that case.

## Measured Token Usage

| Service | Observed single-run usage |
| --- | --- |
| `interview_questions` | Approximately 5,000–5,700 tokens. The dedicated smoke and CLI runs measured 5,016 and 5,730. |
| `cover_letter` | Approximately 7,000–7,900 tokens. Complete usage observations include 7,078 and 7,431 on runs with synthesis failures, and 7,881 on the successful run after the fix. |

These are individual-run observations from host runs. Docker token usage was not measured. Consumption varies with inputs, generated output, and provider behavior.

## API Limits and Known Limitations

- A Groq token-limit header of **8,000** was observed in controlled runs. Free-tier TPM capacity depends on the account, model, and prior usage. A single cover-letter run can consume a substantial portion of the observed budget.
- JSearch uses separate credentials and a separate monthly quota. The current workflow leaves the adapter's `country` at its default of `eg`.
- Interview question count is model-dependent. `max_agent_steps` defaults to `12` and controls the LangGraph recursion limit. HTTP request count is measured separately.
- Job match scores represent coverage of extracted requirements. The matcher compares normalized skill names and does not resolve synonyms or abbreviations.

## Development Scripts

[`scripts/`](scripts/) contains opt-in smoke tests and diagnostics for Groq, the workflow, CLI integration, and structured-output handling. These are development utilities. Running their live paths can consume provider quota. The normal application entry point is `main.py`.

## Future Improvements

- Evaluate token pacing and request management.
- Verify retrieval of usable JSearch listings and investigate intermittent CV analysis synthesis failures.
- Measure a completed combined multi-service execution.

## License

This project is licensed under the [MIT License](LICENSE).
