# Production image for the smartphone assistant API.
#
# Build and run from starter_code/:
#   docker build -t hypersite:latest .
#   docker run --env-file .env -p 8000:8000 hypersite:latest
#
# Two stages: the builder installs the dependencies with uv, and the runtime
# stage copies only the finished virtual environment and the app code onto a
# plain Python image, so uv and the build caches are not shipped.

# ---------------------------------------------------------------------------
# Stage 1: build the virtual environment
# ---------------------------------------------------------------------------
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder

# Compile .py files to bytecode for faster startup, and copy packages into
# the venv instead of hard-linking them from the uv cache (the cache is a
# build-time mount that does not exist in the final image)
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

# annoy (a NeMo Guardrails dependency) ships no prebuilt wheels and is
# compiled from source, which needs a C++ compiler. The compiler stays in
# this stage and is not part of the final image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install only the third-party dependencies first. This layer depends on
# nothing but the lockfile, so it is reused until the dependencies change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

# Copy the application code (.dockerignore keeps tests, .env, caches out)
COPY . /app

# Install the project itself on top of the cached dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# ---------------------------------------------------------------------------
# Stage 2: minimal runtime image
# ---------------------------------------------------------------------------
# Same Python version and Debian release as the builder, so the copied venv
# finds its interpreter at the same path (/usr/local/bin/python3.13)
FROM python:3.13-slim-bookworm

# Run as a dedicated unprivileged user rather than root
RUN groupadd --system app && useradd --system --gid app --create-home app

WORKDIR /app

# Copy the app and its virtual environment, owned by the app user
COPY --from=builder --chown=app:app /app /app

# Use the venv's python and gunicorn without activating it; send Python
# output straight to the container logs
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER app

EXPOSE 8000

# Gunicorn manages 2 Uvicorn worker processes. --preload imports the app
# once before forking; each worker then runs the FastAPI startup (building
# the assistant) on its own.
CMD ["gunicorn", \
     "--worker-class", "uvicorn.workers.UvicornWorker", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "2", \
     "--preload", \
     "main:app"]
