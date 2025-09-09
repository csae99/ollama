# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl ca-certificates bash tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ backend/
COPY frontend/ frontend/
COPY start.sh .

# 👇 Normalize Windows CRLF to LF and ensure execute bit
RUN sed -i 's/\r$//' /app/start.sh && chmod +x /app/start.sh

EXPOSE 8000 8501
ENV BACKEND_URL=http://localhost:8000
ENV OLLAMA_BASE_URL=http://ollama:11434

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/app/start.sh"]
