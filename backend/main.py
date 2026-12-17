import asyncio
import json
import logging
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import settings
from graph.planner_graph import planner_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("demo8.api")

app = FastAPI(title="Demo 8: Autonomous Planner-Executive Agent", version="1.0.0")

origins = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str
    session_id: str = "default_session"


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "demo": "demo8-planner-agent",
        "provider": settings.AI_PROVIDER,
        "model": settings.AI_DEFAULT_MODEL,
    }


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    async def event_generator():
        try:
            async for event in planner_app.astream_plan(
                request.question.strip(), request.session_id
            ):
                yield f"data: {json.dumps(event)}\n\n"
                await asyncio.sleep(0.01)
        except Exception as e:
            logger.exception("Error during planner stream")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/chat/history/{session_id}")
async def get_history(session_id: str):
    history = planner_app.get_history(session_id)
    formatted = []
    for msg in history.messages:
        if msg.type == "human":
            formatted.append({"role": "user", "content": msg.content})
        elif msg.type == "ai" and msg.content:
            formatted.append({"role": "assistant", "content": msg.content})
    return {"session_id": session_id, "messages": formatted}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=True)
