# Stage 1: Deterministic dependency builder
FROM python:3.11.9-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

COPY requirements.lock ./
RUN pip install --no-cache-dir --prefix=/install -r requirements.lock

# Stage 2: Minimal reproducible runtime
FROM python:3.11.9-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY --from=builder /install /usr/local
COPY pyproject.toml requirements.lock ./
COPY src/ ./src/
COPY tests/ ./tests/

# Zero network calls at runtime; verify invariants, run CLI batch, and benchmark
CMD ["sh", "-c", "python -m pytest -q && python -m src.cli && python -m src.benchmark --size 1000"]
