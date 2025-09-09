# backend/main.py
import os
import json
import requests
from typing import List, Optional, Dict, Any, Generator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
# Base URL of the Ollama server.
# In docker-compose this will be "http://ollama:11434".
# If you run Ollama on your host, set OLLAMA_BASE_URL=http://host.docker.internal:11434
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434").rstrip("/")

# Defaults tuned for small/fast models on CPU
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "phi3:mini")
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "0.4"))
DEFAULT_TOP_P = float(os.getenv("DEFAULT_TOP_P", "0.9"))
# Reduce context for speed unless the client overrides via request.options
DEFAULT_NUM_CTX = int(os.getenv("DEFAULT_NUM_CTX", "2048"))

app = FastAPI(title="Ollama Chat Backend", version="1.1.0")

# ------------------------------------------------------------------------------
# CORS
# ------------------------------------------------------------------------------
# Streamlit will be served from the same container; enabling broader CORS helps local dev as well.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten later if needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------------------
# Schemas
# ------------------------------------------------------------------------------
class Message(BaseModel):
    role: str  # "system" | "user" | "assistant"
    content: str

class ChatRequest(BaseModel):
    model: str = Field(default=DEFAULT_MODEL)
    messages: List[Message]
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)
    top_p: float = Field(default=DEFAULT_TOP_P, ge=0.0, le=1.0)
    stream: bool = True
    options: Optional[Dict[str, Any]] = None  # pass-through for advanced params

class PullRequest(BaseModel):
    name: str
    stream: bool = True

# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def _merge_options(req: ChatRequest) -> Dict[str, Any]:
    """
    Merge user-provided options with backend defaults for faster CPU inference.
    Do not override user-provided keys.
    """
    opts = dict(req.options or {})
    # Only set defaults if the client didn't specify them
    opts.setdefault("temperature", req.temperature)
    opts.setdefault("top_p", req.top_p)
    # Reasonable default context size for faster CPU runs
    opts.setdefault("num_ctx", DEFAULT_NUM_CTX)
    return opts

# ------------------------------------------------------------------------------
# Health & Models
# ------------------------------------------------------------------------------
@app.get("/health")
def health() -> Dict[str, Any]:
    """Check app and Ollama health."""
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        r.raise_for_status()
        data = r.json()
        models = [m.get("name") for m in data.get("models", []) if m.get("name")]
        return {"status": "ok", "ollama": "ok", "models_count": len(models)}
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "degraded", "error": str(e)})

@app.get("/models")
def list_models() -> Dict[str, Any]:
    """Return models available in Ollama (equivalent of `ollama list`)."""
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        r.raise_for_status()
        data = r.json()
        # Normalize to only return names
        names = [m.get("name") for m in data.get("models", []) if m.get("name")]
        return {"models": names, "raw": data}
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Failed to contact Ollama: {e}")

# ------------------------------------------------------------------------------
# Chat (Streaming & Non-Streaming)
# ------------------------------------------------------------------------------
def _ollama_chat_stream(payload: dict) -> Generator[bytes, None, None]:
    """
    Stream the assistant content from Ollama /api/chat.
    We yield raw text chunks (assistant content) so the client can render progressively.
    Surface any error messages provided by Ollama during streaming.
    """
    try:
        with requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            stream=True,
            timeout=None
        ) as resp:
            if resp.status_code != 200:
                # Try to extract error message
                try:
                    err = resp.json()
                except Exception:
                    err = {"error": resp.text}
                yield f"\n[Backend error from Ollama: {err}]".encode("utf-8")
                return

            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                # Ollama streams JSON lines. Each line is a JSON object.
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    # Ignore malformed lines silently
                    continue

                # Surface errors if present
                if obj.get("error"):
                    yield f"\n[Ollama error] {obj['error']}\n".encode("utf-8")
                    break

                # For /api/chat the incremental field is under obj["message"]["content"]
                msg = obj.get("message", {})
                chunk = msg.get("content", "")
                if chunk:
                    yield chunk.encode("utf-8")

                if obj.get("done"):
                    break
    except requests.RequestException as e:
        yield f"\n[Network error contacting Ollama: {e}]\n".encode("utf-8")

@app.post("/chat")
def chat(req: ChatRequest):
    """
    POST /chat
    Body:
    {
      "model": "phi3:mini",
      "messages": [{"role":"user","content":"Hello"}],
      "stream": true
    }
    If stream=true, returns a streaming response with plain text chunks.
    If stream=false, returns a single JSON with full text.
    """
    payload = {
        "model": req.model,
        "messages": [m.dict() for m in req.messages],
        "stream": req.stream,
        "options": _merge_options(req),
    }

    if req.stream:
        return StreamingResponse(_ollama_chat_stream(payload), media_type="text/plain")

    # Non-streaming mode: accumulate the response
    try:
        r = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={**payload, "stream": False},
            timeout=600
        )
        r.raise_for_status()
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Failed to contact Ollama: {e}")

    data = r.json()
    # Ollama non-streaming /api/chat returns final message in data["message"]["content"]
    content = (data.get("message") or {}).get("content", "")
    # If Ollama sent an error in non-streaming mode
    if not content and data.get("error"):
        raise HTTPException(status_code=502, detail=f"Ollama error: {data['error']}")
    return {"response": content, "model": req.model}

# ------------------------------------------------------------------------------
# Model Pull (for Streamlit "Pull Model" button)
# ------------------------------------------------------------------------------
def _ollama_pull_stream(payload: dict) -> Generator[bytes, None, None]:
    """
    Stream raw JSONL progress from Ollama /api/pull.
    We pass through lines as text so the frontend can parse and show progress.
    """
    try:
        with requests.post(
            f"{OLLAMA_BASE_URL}/api/pull",
            json=payload,
            stream=True,
            timeout=None  # pulling can take a long time
        ) as resp:
            if resp.status_code != 200:
                try:
                    err = resp.json()
                except Exception:
                    err = {"error": resp.text}
                yield (json.dumps({"error": err}) + "\n").encode("utf-8")
                return

            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                # Each line is a JSON object (JSONL) from Ollama with keys like:
                # status, digest, total, completed, error, done, etc.
                yield (line + "\n").encode("utf-8")
    except requests.RequestException as e:
        yield (json.dumps({"error": f"Network error contacting Ollama: {e}"}) + "\n").encode("utf-8")

@app.post("/pull")
def pull(req: PullRequest):
    """
    POST /pull
    Body: {"name":"mistral","stream":true}
    Streams newline-delimited JSON (JSONL) with status/progress from Ollama,
    or returns a single JSON when stream=false.
    """
    payload = {"name": req.name, "stream": req.stream}
    if req.stream:
        return StreamingResponse(_ollama_pull_stream(payload), media_type="text/plain")
    else:
        try:
            r = requests.post(
                f"{OLLAMA_BASE_URL}/api/pull",
                json={**payload, "stream": False},
                timeout=1800
            )
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            raise HTTPException(status_code=502, detail=f"Failed to pull model via Ollama: {e}")
