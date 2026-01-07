import os
from typing import List, Dict
import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "120"))

class LLMError(RuntimeError):
    pass

def call_llm(messages: List[Dict[str, str]]) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.2},
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        resp.raise_for_status()
        data = resp.json()
        return (data.get("message") or {}).get("content") or ""
    except requests.RequestException as e:
        raise LLMError(f"Failed to call Ollama at {OLLAMA_URL}: {e}") from e
    except ValueError as e:
        raise LLMError(f"Invalid JSON from Ollama: {e}") from e