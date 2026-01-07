from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Dict, Any

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from db import init_db
from orchestrator import chat, escalate

app = FastAPI(title="Support Bot API (Local LLM + Web Tool Loop)")
app.mount("/static", StaticFiles(directory=".", html=True), name="static")
@app.get("/")
def index():
    return FileResponse("chat.html")

# CORS so your HTML page can call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # ok for local testing
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()

# Pre-load embedding model at startup for faster first query
@app.on_event("startup")
async def startup_event():
    try:
        from rag import preload_embedding_model
        preload_embedding_model()
        print("✓ Embedding model pre-loaded")
    except Exception as e:
        print(f"⚠ Warning: Could not pre-load embedding model: {e}")

class ChatRequest(BaseModel):
    sessionId: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)

class ChatResponse(BaseModel):
    reply: str
    actions: list
    confidence: str
    needsFollowUp: bool
    mode: str

class TicketRequest(BaseModel):
    sessionId: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)
    details: str = Field(..., min_length=1)

@app.get("/health")
def health() -> Dict[str, Any]:
    return {"ok": True}

@app.post("/chat", response_model=ChatResponse)
async def chat_route(req: ChatRequest) -> Dict[str, Any]:
    return await chat(session_id=req.sessionId, user_message=req.message)

@app.post("/ticket")
async def ticket_route(req: TicketRequest) -> Dict[str, Any]:
    return await escalate(session_id=req.sessionId, summary=req.summary, details=req.details)