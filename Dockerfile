# Production container for BCI Longitudinal Lakehouse API + Interactive Clinical Dashboard
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BCI_LAKEHOUSE_URI=/data/lakehouse

WORKDIR /app

# Install uv for fast deterministic installation
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml README.md LICENSE CITATION.cff ./
COPY schemas ./schemas
COPY src ./src

RUN uv pip install --system --no-cache ".[api,mne,xdf]" \
    && mkdir -p /data/lakehouse

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["sh", "-c", "bci-lake serve \"$BCI_LAKEHOUSE_URI\" --host 0.0.0.0 --port 8000"]
