# PathTrack service image: FastAPI + ONNX Runtime. One image for local Docker,
# AWS Lambda and Kubernetes (product-spec.md Section 6).
#
#   make docker-build docker-run      then: curl localhost:8080/healthz
#
# Every image is pinned by version and by multi-arch digest (amd64 + arm64), so
# CI (amd64) and the maintainer's Mac (arm64) build from the same Dockerfile.

FROM python:3.12.16-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS base
FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv
FROM public.ecr.aws/awsguru/aws-lambda-adapter:1.1.0@sha256:17cfd08eff1dfea3f6a9a1e9c65fdac80aa4919b6085e746615530f43f57d2f1 AS lambda-adapter

# --- Builder: the virtual environment. uv and its cache stay in this stage. ------
FROM base AS builder
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app

# UV_COMPILE_BYTECODE: Lambda's filesystem is read-only, so .pyc files missing
#   from the image would be recompiled on every cold start.
# UV_PYTHON_DOWNLOADS=never: use the base image's Python, or fail the build.
ENV UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never

# Dependencies first: this layer is rebuilt only when the lock changes. `train`
# isn't a default group and --no-dev drops `dev`, so only the runtime set installs.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Then the pathtrack package. Hatchling reads the version from src/ and needs the
# README and LICENSE. --no-editable copies the package into the environment, so
# the final stage doesn't need src/.
COPY README.md LICENSE ./
COPY src/ src/
RUN uv sync --frozen --no-dev --no-editable

# --- Final image -----------------------------------------------------------------
FROM base

# On Lambda, extensions in /opt/extensions start with the function: this one turns
# each Function URL event into an HTTP request to the app. Elsewhere it's unused.
COPY --from=lambda-adapter /lambda-adapter /opt/extensions/lambda-adapter

WORKDIR /app
COPY --from=builder /app/.venv .venv
COPY predict.py ./
COPY models/ models/
COPY web/ web/
COPY examples/ examples/

# The app and the Lambda adapter both read PORT. The adapter waits for the
# readiness path before it forwards traffic.
# ORT_DISABLE_TELEMETRY: ONNX Runtime sends telemetry to Microsoft by default. Set
#   here, not in Python: a first event may be sent before a Python call turns it off.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    ORT_DISABLE_TELEMETRY=1 \
    AWS_LWA_READINESS_CHECK_PATH=/healthz

# Non-root, with a numeric ID so Kubernetes can enforce runAsNonRoot. The files
# above stay owned by root, so the app can't change them.
USER 10001:10001

EXPOSE 8080

# For Docker only: Lambda uses the adapter's check, Kubernetes its own probes.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/healthz', timeout=2)"]

# predict.py runs uvicorn on 0.0.0.0:$PORT.
CMD ["python", "predict.py"]
