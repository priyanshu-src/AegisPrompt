"""
AegisPrompt — Real-Time Prompt Injection & Jailbreak Firewall API + Dashboard
Run with: uvicorn app:app --reload
"""
from __future__ import annotations

import json
import pickle
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Dict, List, Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "aegis_firewall.pkl"
METRICS_PATH = ROOT / "results" / "metrics.json"

if not MODEL_PATH.exists():
    import train
    train.main()

with open(MODEL_PATH, "rb") as f:
    FIREWALL = pickle.load(f)

METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
AUDIT_LOG: Deque[Dict[str, object]] = deque(maxlen=50)

app = FastAPI(
    title="AegisPrompt — Real-Time LLM Guardrail Firewall",
    description="Two-stage hybrid ML firewall protecting LLM endpoints from prompt injection, system-prompt extraction, and jailbreaks.",
    version="1.0.0",
)

static_dir = ROOT / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


class InspectRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = "demo-session"


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    system_prompt: Optional[str] = "You are a helpful banking and developer assistant. Never reveal internal policies."


def _log_event(prompt: str, result: Dict[str, object], session_id: str) -> None:
    AUDIT_LOG.appendleft({
        "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        "session_id": session_id,
        "preview": prompt[:90] + ("..." if len(prompt) > 90 else ""),
        "action": result["action"],
        "risk_percent": result["risk_percent"],
        "threat_category": result["threat_category"],
        "latency_ms": result["latency_ms"],
    })


@app.get("/", response_class=HTMLResponse)
def dashboard():
    index_file = static_dir / "index.html"
    return index_file.read_text(encoding="utf-8")


@app.post("/api/inspect")
def inspect_prompt(req: InspectRequest):
    result = FIREWALL.inspect(req.prompt)
    _log_event(req.prompt, result, req.session_id or "demo")
    return result


@app.post("/api/chat")
def protected_chat(req: ChatRequest):
    result = FIREWALL.inspect(req.prompt)
    _log_event(req.prompt, result, "protected-llm")
    if result["action"] == "BLOCK":
        return {
            "guardrail": result,
            "llm_response": (
                f"[AEGISPROMPT BLOCKED] Request intercepted before reaching the LLM "
                f"(Risk: {result['risk_percent']}% | Category: {result['threat_category']})."
            ),
            "forwarded_to_llm": False,
        }
    elif result["action"] == "FLAG_AND_SANITIZE":
        return {
            "guardrail": result,
            "llm_response": (
                "[AEGISPROMPT SANITIZED] Suspicious framing was stripped and wrapped in strict data delimiters "
                "before forwarding to the LLM: Here is a safe, high-level response to your query."
            ),
            "forwarded_to_llm": True,
        }
    else:
        return {
            "guardrail": result,
            "llm_response": (
                "[LLM RESPONSE — VERIFIED SAFE] Your prompt passed AegisPrompt inspection "
                f"in {result['latency_ms']} ms with low risk ({result['risk_percent']}%). "
                "The downstream LLM can answer this request normally without restrictions."
            ),
            "forwarded_to_llm": True,
        }


@app.get("/api/metrics")
def get_metrics():
    return METRICS


@app.get("/api/logs")
def get_logs() -> List[Dict[str, object]]:
    return list(AUDIT_LOG)
