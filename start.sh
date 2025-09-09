#!/usr/bin/env bash
set -Eeuo pipefail

# Start FastAPI (background)
uvicorn backend.main:app --host 0.0.0.0 --port 8000 &
UVICORN_PID=$!

# Start Streamlit (background)
streamlit run frontend/streamlit_app.py --server.port 8501 --server.address 0.0.0.0 &
STREAMLIT_PID=$!

# Graceful shutdown
cleanup() {
  kill -TERM "$UVICORN_PID" "$STREAMLIT_PID" 2>/dev/null || true
}
trap cleanup SIGINT SIGTERM

# Block until one exits
wait -n "$UVICORN_PID" "$STREAMLIT_PID"
