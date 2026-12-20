FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --no-cache-dir -r requirements.txt

COPY core/ core/
COPY agents/ agents/
COPY infra/ infra/
COPY data/sample_cases/ data/sample_cases/
COPY main.py workflow.py ./

ENTRYPOINT ["python", "main.py"]

CMD ["--case", "interview_questions"]
