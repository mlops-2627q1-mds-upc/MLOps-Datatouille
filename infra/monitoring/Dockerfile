# Monitoring job. Build from the repo root: docker build -f infra/monitoring/Dockerfile -t imap-monitor .
# Python 3.12: alibi-detect pins numba, which has no wheels for 3.13. Only the packages that the
# job needs are copied, so an import of the training or inference code fails at startup.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements-monitoring.txt requirements-monitoring.txt
RUN pip install -r requirements-monitoring.txt

COPY src/__init__.py src/config.py src/
COPY src/database/ src/database/
COPY src/monitoring/ src/monitoring/

EXPOSE 8001

CMD ["sh", "-c", "[ -f data/monitoring/reference.npz ] || python -m src.monitoring.reference; exec python -m src.monitoring.exporter"]
