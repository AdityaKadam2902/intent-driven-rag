FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
COPY web/requirements.txt ./web/requirements.txt
RUN pip install --upgrade pip && \
    pip install -r requirements.txt -r web/requirements.txt

COPY pyproject.toml ./pyproject.toml
COPY app ./app
COPY web ./web
COPY samples ./samples
COPY scripts ./scripts
COPY evaluation ./evaluation

RUN pip install --no-deps -e . && \
    adduser --disabled-password --gecos "" appuser && \
    mkdir -p /app/web/data/staging && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "web.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
