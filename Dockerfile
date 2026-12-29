FROM python:3.12.15-slim-bookworm@sha256:6a0e06f5ba0b373d051aabd3fffb9b873f27f9a2a3a14bcbe37dee6f0e3bbc70 AS backend

COPY --from=ghcr.io/astral-sh/uv:0.13.0@sha256:cdc6093146eb3ff6a40107b38f008b789e050e77ad87865e381d9917da55a168 /uv /usr/local/bin/uv

ENV LANG=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    YOUTUBE_ANALYTICS_DOCKER=1 \
    HF_HOME=/app/models/huggingface \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
COPY src/ ./src/

RUN uv sync --locked --no-default-groups --group cpu --extra postgres --no-cache \
    && groupadd --gid 1000 app \
    && useradd --uid 1000 --gid app --create-home app \
    && mkdir -p /app/runtime /app/data /app/models \
    && chown app:app /app/runtime /app/data /app/models

COPY db/migrations/ ./db/migrations/
USER app

CMD ["python", "-m", "youtube_analytics"]

FROM backend AS test

USER root
RUN uv sync --locked --no-default-groups --group cpu --group dev --extra postgres --no-cache
COPY tests/ ./tests/
USER app
ENV YOUTUBE_ANALYTICS_DOCKER=0

CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]

FROM backend AS runtime
