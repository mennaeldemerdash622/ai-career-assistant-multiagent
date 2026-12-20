# AI Career Assistant

**From a candidate profile to practical next steps for a job application.**

A Python CLI that helps candidates prepare for job applications. It uses structured candidate profiles and job information to analyze CVs, draft cover letters, generate interview questions, and find job listings with skill matching. The CLI runs one bundled synthetic sample at a time.

![Python 3.13](https://img.shields.io/badge/Python-3.13-F28C28?style=flat-square&logo=python&logoColor=17120F) ![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-E7B84B?style=flat-square) ![LangChain](https://img.shields.io/badge/LangChain-Agents-17120F?style=flat-square) ![Groq](https://img.shields.io/badge/Groq-Inference-F28C28?style=flat-square) ![Pydantic](https://img.shields.io/badge/Pydantic-Validation-E7B84B?style=flat-square)

## Core Features

| Service | Description |
| --- | --- |
| CV Analysis | Compare a structured candidate profile with a target job description to identify strengths, skills the profile does not mention, and actionable improvements. |
| Cover Letter | Generate a tailored cover letter from the candidate profile and target role or job context. |
| Interview Questions | Generate role-specific technical and behavioral interview questions. |
| Job Search and Skill Matching | Fetch one page of listings via JSearch and calculate skill coverage for eligible listings among the first three returned, using extracted job requirements. |

## Verification Scope

Interview Questions Generation, CV Analysis, and Cover Letter Generation have been executed live in Docker using synthetic sample data. Those individual runs exercised the Supervisor workflow and the corresponding specialized workers.

Job Search has offline tests for API response handling and skill matching. Successful live job retrieval remains unconfirmed. Combined multi-worker execution within a single live Supervisor graph remains unverified.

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
- **Workflow and agents** route ready services. `workflow.py` builds a LangGraph graph with the workers for the requested services. The Supervisor uses handoff tools to delegate work, and each worker returns control to the Supervisor. After the graph finishes, synthesis structures the worker responses as a `CareerDraft` using `json_schema` and Pydantic validation.
- **Infrastructure and matching** configure Groq and fetch a page of jobs. Job search runs directly through the workflow, outside the Supervisor graph. Groq extracts explicitly stated required skills from eligible listings, and Python calculates coverage using normalized text matches. The separate `job_matching_agent` and `search_jobs` tool are available for direct use outside this CLI path.

The job search adapter defaults to Egypt (`eg`). Skill coverage measures overlap with extracted requirements. Matching ignores case and surrounding whitespace. It does not expand synonyms or abbreviations.

| Supervisor worker | Responsibility |
| --- | --- |
| `cv_analyst_agent` | Compare the candidate profile with the target job description and suggest truthful CV improvements. |
| `cover_letter_agent` | Draft a tailored letter using the candidate profile and target role or job context. |
| `interview_preparation_agent` | Generate technical and behavioral questions adapted to the target role and available experience level. |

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

**Schema validation** checks the shape and types of the JSON request. **Readiness validation** checks whether it has the inputs required by its service. The workflow then invokes the Supervisor or the job-search path and assembles a `CareerResult`. This result can contain structured outputs, trace events, and service errors.

## Technology Stack

| Area | Technology |
| --- | --- |
| Runtime and CLI | Python 3.13, `argparse` |
| Data contracts and settings | Pydantic, Pydantic Settings, `python-dotenv` |
| Agent orchestration | LangChain, LangGraph, `langgraph-supervisor` |
| Providers | Groq via `langchain-groq`, JSearch via HTTPX |
| Containers | Docker, Python 3.13 slim base image |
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
Dockerfile           Linux container definition
requirements.txt     Pinned runtime dependencies
requirements-dev.txt Runtime pins plus test dependencies
LICENSE              MIT license
```

## Installation

On Windows, use Python 3.13 and run the following from the project root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

For a runtime-only install, use `python -m pip install -r requirements.txt`. For a containerized setup, see [Docker](#docker).

## Environment Configuration

If you do not already have a local `.env`, copy the template, then fill in the settings locally. `.gitignore` excludes the real `.env`.

```powershell
Copy-Item .env.example .env
```

| Variable | Purpose or default |
| --- | --- |
| `GROQ_API_KEY`, `GROQ_MODEL` | Required for service execution. Set the model to one available to your Groq account. |
| `JSEARCH_API_KEY` | Separate credential required for `job_search`. |
| `TEMPERATURE`, `MAX_RETRIES`, `MAX_AGENT_STEPS` | Defaults are `0.0`, `2`, and `12` respectively. They control model sampling, SDK retries, and the LangGraph recursion limit. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Keep tracing `false` for the CLI. The API key is optional and the project label defaults to `ai-career-assistant`. |
| `APP_ENV` | `local` by default. `production` is also accepted by the settings schema. |

The CLI loads `.env` once with `override=False`, so existing process environment variables take precedence.

## CLI Usage

```powershell
python main.py --help
python main.py --case cv_analysis --show-content
python main.py --case cover_letter --show-content
python main.py --case interview_questions --show-content
python main.py --case job_search
python main.py --case missing_requirements
```

`--case` accepts one of the five predefined names. The default output includes result counts, the number of trace events, and any workflow errors. `--show-content` displays the generated CV analysis, cover letter, or interview questions when available. For job search, the CLI displays job and match counts. The structured job listings and match details are available in `CareerResult`.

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

## Docker

From the project root, use Docker in Linux container mode. Build the image and pass your local configuration at runtime.

```powershell
docker build -t ai-career-assistant .
docker run --rm --env-file .env ai-career-assistant --case interview_questions --show-content
```

Replace `interview_questions` with the case you want to run. The image uses the `python:3.13-slim` base image and installs the pinned runtime dependencies. The local `.env` stays outside the image. See [Environment Configuration](#environment-configuration) for the settings each service needs.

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

The offline suite uses synthetic fixtures and test doubles. Install `requirements-dev.txt` before running it.

## Development Utilities

[`scripts/`](scripts/) contains optional smoke-test and diagnostic entry points. Some scripts contact external providers when run. Use `main.py` for normal CLI usage.

## Limitations

- **External providers:** Service execution depends on Groq or JSearch, according to the selected service. Provider rate limits may affect request availability and execution frequency.
- **Model variability and human review:** Generated content can vary between runs. Review CV recommendations, interview questions, and cover letters before professional use.
- **Job retrieval:** Results depend on JSearch availability, valid credentials, and the listings returned for the query.
- **Multi-agent routing:** The Supervisor uses an LLM to select specialized workers. Combined multi-worker live execution remains unverified.

## Future Improvements

- Develop a web-based user interface.
- Improve execution monitoring and observability.
- Introduce automated output-quality evaluation.
- Measure and evaluate combined multi-service execution.
- Enhance job matching through semantic similarity.
- Improve error handling and structured execution reporting.

## License

This project is licensed under the [MIT License](LICENSE).
