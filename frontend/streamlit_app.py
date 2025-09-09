# frontend/streamlit_app.py
import os
import json
import requests
import streamlit as st
from typing import List, Dict, Any

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Ollama Chat", page_icon="🤖", layout="centered")
st.title("🤖 Local Chatbot (Ollama + FastAPI + Streamlit)")

# ----------------------------
# Helpers
# ----------------------------
def fetch_models() -> List[str]:
    """Fetch available model tags from backend."""
    try:
        r = requests.get(f"{BACKEND_URL}/models", timeout=10)
        r.raise_for_status()
        data = r.json()
        models = data.get("models", [])
        return models or ["llama3", "mistral", "llama2"]
    except Exception:
        return ["llama3", "mistral", "llama2"]

def default_model_index(models: List[str]) -> int:
    """
    Prefer smaller/faster models for CPU:
    1) mistral*, 2) phi3:mini*, 3) llama3:8b-instruct*, 4) llama3*, else first.
    Works with tags like 'mistral:latest' by matching prefix.
    """
    priority_prefixes = [
        "mistral",
        "phi3:mini",
        "llama3:8b-instruct",
        "llama3",
        "llama2",
    ]
    # If user just pulled something, prefer that
    preferred = st.session_state.get("preferred_model")
    if preferred:
        for i, m in enumerate(models):
            if m == preferred or m.startswith(preferred):
                return i

    for pref in priority_prefixes:
        for i, m in enumerate(models):
            if m.startswith(pref):
                return i
    return 0 if models else 0

def get_ayurveda_default_prompt() -> str:
    return (
        "You are an Ayurvedic health assistant. Answer strictly according to Ayurveda "
        "principles (Doshas—Vata, Pitta, Kapha; Prakriti; Dinacharya; Ritucharya; "
        "Dravya Guna; basic herbs and home remedies). Use simple, respectful language. "
        "Do NOT provide modern medical diagnosis or prescriptions. If the user asks for "
        "medical treatment, advise consulting a qualified Ayurvedic physician. "
        "If you are unsure, say so and suggest safe, general lifestyle guidance. "
        "Always include a brief disclaimer at the end that this is for educational purposes only."
    )

# ----------------------------
# Sidebar
# ----------------------------
st.sidebar.header("Settings")

available_models = fetch_models()
model = st.sidebar.selectbox(
    "Model",
    options=available_models,
    index=default_model_index(available_models)
)

# Defaults chosen for factual, grounded answers on smaller models
temperature = st.sidebar.slider("Temperature", 0.0, 2.0, 0.4, 0.1)
top_p = st.sidebar.slider("Top-p", 0.0, 1.0, 0.9, 0.05)

# Ayurveda-focused default prompt (editable)
system_prompt = st.sidebar.text_area(
    "System Prompt (optional)",
    value=get_ayurveda_default_prompt(),
    help="Sets the behavior of the assistant. Default is Ayurveda-specific, but you can edit it."
)

# Pull Model UI (requires backend /pull endpoint)
with st.sidebar.expander("Models", expanded=True):
    st.write("Available models in Ollama:")
    if available_models:
        st.code("\n".join(available_models))
    else:
        st.caption("No models found yet. Pull one below.")

    st.caption("Suggestions: `mistral`, `phi3:mini`, `llama3:8b-instruct-q4_K_M`")
    model_to_pull = st.text_input(
        "Model to pull",
        placeholder="e.g. mistral",
        help="Exact tag from Ollama Hub. Try smaller models on CPU."
    )
    c1, c2 = st.columns([1, 1])
    pull_clicked = c1.button("⬇️ Pull model", use_container_width=True)
    refresh_clicked = c2.button("🔄 Refresh list", use_container_width=True)

    if refresh_clicked:
        st.experimental_rerun()

    if pull_clicked:
        if not model_to_pull.strip():
            st.warning("Please enter a model name to pull (e.g., 'mistral').")
        else:
            st.info(f"Pulling model `{model_to_pull}`. This may take a few minutes on first download.")
            log_area = st.empty()
            status_text = st.empty()
            progress = st.progress(0.0)
            try:
                with requests.post(
                    f"{BACKEND_URL}/pull",
                    json={"name": model_to_pull.strip(), "stream": True},
                    stream=True,
                    timeout=None
                ) as resp:
                    if resp.status_code != 200:
                        try:
                            err = resp.json()
                        except Exception:
                            err = {"error": resp.text}
                        st.error(f"Backend error: {err}")
                    else:
                        logs = ""
                        last_pct = 0.0
                        for line in resp.iter_lines(decode_unicode=True):
                            if not line:
                                continue
                            logs += line + "\n"
                            log_area.code(logs, language="json")
                            # Attempt to parse progress
                            try:
                                obj = json.loads(line)
                            except Exception:
                                obj = {}
                            if "error" in obj:
                                status_text.error(f"Error: {obj.get('error')}")
                                break
                            status = obj.get("status", "")
                            if isinstance(obj.get("total"), int) and isinstance(obj.get("completed"), int) and obj["total"] > 0:
                                pct = min(1.0, obj["completed"] / obj["total"])
                                if pct - last_pct >= 0.005:
                                    progress.progress(pct)
                                    status_text.write(f"{status} — {pct*100:.1f}%")
                                    last_pct = pct
                            else:
                                if status:
                                    status_text.write(status)
                            if status.lower() == "success" or obj.get("done") is True:
                                progress.progress(1.0)
                                status_text.success("Model pull complete ✅")
                                break
                # Prefer the newly pulled model next render
                st.session_state["preferred_model"] = model_to_pull.strip()
                st.success(f"Finished pulling `{model_to_pull}`. Refreshing list...")
                st.experimental_rerun()
            except Exception as e:
                st.error(f"Pull request failed: {e}")

# Clear chat button
def reset_chat():
    st.session_state.messages = []
    if system_prompt.strip():
        st.session_state.messages.append({"role": "system", "content": system_prompt.strip()})
st.sidebar.button("🗑️ Clear Chat", on_click=reset_chat)

# Health block
with st.sidebar.expander("Health"):
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=5)
        ok = r.status_code == 200 and r.json().get("ollama") == "ok"
        st.write("Backend:", "✅" if ok else "⚠️")
        st.code(json.dumps(r.json(), indent=2))
    except Exception as e:
        st.write("Backend: ❌")
        st.write(str(e))

# ----------------------------
# Session state & history
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages: List[Dict[str, str]] = []
    if system_prompt.strip():
        st.session_state.messages.append({"role": "system", "content": system_prompt.strip()})

# Render chat history (skip system)
for msg in st.session_state.messages:
    if msg["role"] == "system":
        continue
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Chat History Viewer ---
with st.sidebar.expander("Chat History", expanded=False):
    if len(st.session_state.messages) > 1:  # skip system prompt
        for i, msg in enumerate(st.session_state.messages):
            if msg["role"] == "system":
                continue
            st.markdown(f"**{msg['role'].capitalize()}:** {msg['content']}")
    else:
        st.caption("No chat history yet.")

    # Download chat as text
    if len(st.session_state.messages) > 1:
        chat_text = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages if m['role'] != 'system'])
        st.download_button(
            label="📥 Download Chat",
            data=chat_text,
            file_name="chat_history.txt",
            mime="text/plain"
        )

# ----------------------------
# User input & response
# ----------------------------
user_input = st.chat_input("Ask me anything about Ayurveda…")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        stream_placeholder = st.empty()
        collected = ""
        payload = {
            "model": model,
            "messages": st.session_state.messages,  # includes system + history
            "stream": True,
            "temperature": temperature,
            "top_p": top_p,
        }

        try:
            with st.spinner("Thinking… (CPU inference can take a bit on first response)"):
                with requests.post(f"{BACKEND_URL}/chat", json=payload, stream=True, timeout=None) as resp:
                    if resp.status_code != 200:
                        try:
                            err = resp.json()
                        except Exception:
                            err = {"error": resp.text}
                        stream_placeholder.error(f"Backend error: {err}")
                    else:
                        for chunk in resp.iter_content(chunk_size=None):
                            if not chunk:
                                continue
                            text = chunk.decode("utf-8")
                            collected += text
                            stream_placeholder.markdown(collected)
        except Exception as e:
            stream_placeholder.error(f"Request failed: {e}")

    # Append disclaimer automatically (Ayurveda safety)
    if collected.strip():
        disclaimer = (
            "\n\n> **Disclaimer:** This information is for educational purposes only and "
            "is not a substitute for professional medical advice. Consult a qualified "
            "Ayurvedic physician for diagnosis and treatment."
        )
        final_text = collected + disclaimer
    else:
        final_text = collected

    # Save assistant reply
    st.session_state.messages.append({"role": "assistant", "content": final_text})
