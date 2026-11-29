# syntax=docker/dockerfile:1

# ---------------------------
# Stage 1: build the virtual environment with uv
# ---------------------------
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder

# Compile bytecode for faster startup, copy files instead of hard-linking
# (the uv cache is a separate mount), and use the image's own Python.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

# annoy (a nemoguardrails dependency) has no wheel and is compiled from source
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies only. This layer is cached and rebuilds
# only when pyproject.toml or uv.lock change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

# Copy the application source and install the project itself
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev


# ---------------------------
# Stage 2: minimal runtime image
# ---------------------------
FROM python:3.13-slim

# Run as a dedicated non-root user. It gets a home directory because
# nemoguardrails caches its embedding model under ~/.cache at runtime.
RUN groupadd --system app \
    && useradd --system --gid app --create-home --home-dir /home/app app

WORKDIR /app

# Only the app and its virtual environment; no compilers or uv
COPY --from=builder --chown=app:app /app /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER app

EXPOSE 8000

# Gunicorn manages 2 Uvicorn workers; --preload loads the app once before forking.
# Secrets and settings are passed at runtime: docker run --env-file .env ...
CMD ["gunicorn", \
     "--worker-class", "uvicorn.workers.UvicornWorker", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "2", \
     "--preload", \
     "main:app"]
