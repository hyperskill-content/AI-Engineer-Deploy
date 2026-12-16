# ---------------------------
# Build stage: install the dependencies with uv
# ---------------------------
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder

# Compile bytecode for faster startup, copy files instead of linking them,
# and use the image's Python instead of downloading one
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

# annoy (a nemoguardrails dependency) is compiled from source: it needs g++ in this stage only.
# Its default flags include -march=native, which ties the binary to the build machine's CPU:
# use portable flags so the image runs on any x86_64 host (e.g. an EC2 instance)
RUN apt-get update && \
    apt-get install -y --no-install-recommends g++ && \
    rm -rf /var/lib/apt/lists/*
ENV ANNOY_COMPILER_ARGS="-D_CRT_SECURE_NO_WARNINGS,-fpermissive,-O3,-ffast-math,-fno-associative-math,-DANNOYLIB_MULTITHREADED_BUILD,-std=c++14"

WORKDIR /app

# Install the dependencies first (cached layer, rebuilt only when the lockfile changes)
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

# Copy the source code and install the project
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# ---------------------------
# Runtime stage: only Python, the virtual environment and the code
# ---------------------------
FROM python:3.13-slim-bookworm

# Run the application as a dedicated non-root user
RUN groupadd --system app && \
    useradd --system --gid app --create-home app

WORKDIR /app
COPY --from=builder /app /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER app

EXPOSE 8000

CMD ["gunicorn", \
     "--worker-class", "uvicorn.workers.UvicornWorker", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "2", \
     "--preload", \
     "main:app"]
