# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# agentic-research-engine - production image
# Multi-stage build: dependencies are compiled in the builder stage and only
# the resulting virtualenv is copied into the slim runtime image.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

# Build-time tooling needed for any dependency without wheels
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt


# ---------------------------------------------------------------------------
# Runtime stage
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Run as an unprivileged user (security best practice)
RUN groupadd --system app && useradd --system --gid app --create-home app

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app app.py .
COPY --chown=app:app agents/ agents/
COPY --chown=app:app core/ core/
COPY --chown=app:app tools/ tools/
COPY --chown=app:app data/python_peps.json data/
COPY --chown=app:app .streamlit/config.toml .streamlit/
COPY --chown=app:app reports/qwen3-local-evaluation.json reports/

USER app

EXPOSE 8501

# Container health check against Streamlit's health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health').read()" || exit 1

# Secrets (OPENAI_API_KEY, TAVILY_API_KEY) are injected at run time:
#   docker run --env-file .env -p 8501:8501 agentic-research-engine
CMD ["streamlit", "run", "app.py"]
