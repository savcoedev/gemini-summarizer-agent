"""
FastAPI HTTP server exposing the ADK summarization agent via HTTP.
Uses Vertex AI Express (API key) for Gemini model calls.
"""

import os
import logging
import uuid
from contextlib import asynccontextmanager

# Configure Vertex AI Express before any ADK/genai imports
# GOOGLE_API_KEY + GOOGLE_GENAI_USE_VERTEXAI=1 = Vertex AI Express mode
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "1"
# GOOGLE_API_KEY is injected via Cloud Run secret

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types as genai_types

from agent import create_agent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SummarizeRequest(BaseModel):
    text: str
    session_id: str | None = None


class SummarizeResponse(BaseModel):
    summary: str
    session_id: str
    model: str = "gemini-2.5-flash-lite"
    backend: str = "vertex-ai-express"


runner: Runner | None = None
session_service: InMemorySessionService | None = None
APP_NAME = "summarizer-app"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global runner, session_service
    has_key = bool(os.environ.get("GOOGLE_API_KEY"))
    logger.info(f"Initializing ADK agent — Vertex AI Express mode, api_key={has_key}")
    agent = create_agent()
    session_service = InMemorySessionService()
    runner = Runner(agent=agent, app_name=APP_NAME, session_service=session_service)
    logger.info("Agent ready.")
    yield


app = FastAPI(
    title="Gemini Text Summarizer Agent",
    description="ADK-powered text summarization using Gemini 2.5 Flash Lite via Vertex AI Express.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "agent": "summarizer",
        "model": "gemini-2.5-flash-lite",
        "backend": "vertex-ai-express",
    }


@app.post("/summarize", response_model=SummarizeResponse)
async def summarize(request: SummarizeRequest):
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="'text' field must not be empty.")

    session_id = request.session_id or str(uuid.uuid4())

    session = await session_service.get_session(
        app_name=APP_NAME, user_id="user", session_id=session_id
    )
    if session is None:
        session = await session_service.create_session(
            app_name=APP_NAME, user_id="user", session_id=session_id
        )

    prompt = f"Please summarize the following text:\n\n{request.text}"
    message = genai_types.Content(
        role="user",
        parts=[genai_types.Part(text=prompt)],
    )

    summary_parts = []
    async for event in runner.run_async(
        user_id="user",
        session_id=session_id,
        new_message=message,
    ):
        if event.is_final_response() and event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    summary_parts.append(part.text)

    if not summary_parts:
        raise HTTPException(status_code=500, detail="Agent returned no response.")

    return SummarizeResponse(
        summary=" ".join(summary_parts).strip(),
        session_id=session_id,
    )


@app.get("/")
async def root():
    return {
        "service": "Gemini Text Summarizer Agent",
        "description": "ADK agent using Gemini 2.5 Flash Lite via Vertex AI Express",
        "endpoints": {
            "POST /summarize": "Summarize text. Body: {\"text\": \"...\"}",
            "GET /health": "Health check",
        },
    }
