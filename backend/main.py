"""
FastAPI Backend Application for Demo 5 (Single Step MCP Tool Calling).
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import tempfile
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import settings
from rag.document_service import document_service
from graph.mcp_graph import mcp_graph_app
from langchain_core.messages import HumanMessage, AIMessage

from contextlib import asynccontextmanager, AsyncExitStack
from langchain.mcp import MCPAdapter
import sys
import os
import asyncio
import logging
import re
import json

MCP_SERVERS_FILE = os.path.join(os.path.dirname(__file__), "data", "mcp_servers.json")

mcp_state = {
    "connections": {}, # keyed by url, value: {"session": session}
    "tasks": {} # keyed by url, value: asyncio.Task
}

class _SecretRedactingFilter(logging.Filter):
    """Masks API keys/tokens in query strings (e.g. Tavily MCP URL ?tavilyApiKey=...) in every log line."""
    _pattern = re.compile(r"((?:api[_-]?key|apikey|token|key|secret)=)[^&\s\"']+", re.IGNORECASE)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            red = self._pattern.sub(r"\1***", msg)
            if red != msg:
                record.msg, record.args = red, ()
        except Exception:
            pass
        return True


def _install_log_redaction() -> None:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    f = _SecretRedactingFilter()
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access", "httpx", "mcp"):
        lg = logging.getLogger(name)
        lg.addFilter(f)
        for h in lg.handlers:
            h.addFilter(f)


def _redact(url: str) -> str:
    from graph.mcp_graph import _redact_url
    return _redact_url(url)


def save_mcp_servers():
    os.makedirs(os.path.dirname(MCP_SERVERS_FILE), exist_ok=True)
    with open(MCP_SERVERS_FILE, "w") as f:
        json.dump(list(mcp_state["tasks"].keys()), f)

def load_mcp_servers():
    if os.path.exists(MCP_SERVERS_FILE):
        with open(MCP_SERVERS_FILE, "r") as f:
            return json.load(f)
    return [
        "http://127.0.0.1:8001/sse", # Subscriptions
        "http://127.0.0.1:8002/sse", # Weather
        "http://127.0.0.1:8003/sse"  # GitHub
    ]


def _expand_secrets(text: str) -> str:
    """Replace ${NAME} placeholders (e.g. ?tavilyApiKey=${TAVILY_API_KEY}) with values from the
    environment or backend/.env, so saved MCP server URLs never contain the secret itself."""
    from dotenv import dotenv_values
    env_file = dotenv_values(os.path.join(os.path.dirname(__file__), ".env"))

    def sub(m):
        name = m.group(1)
        value = os.environ.get(name) or env_file.get(name)
        if not value:
            raise ValueError(f"Environment variable {name} is not set (needed by an MCP server URL).")
        return value
    return re.sub(r"\$\{([A-Z0-9_]+)\}", sub, text)


async def mcp_connection_worker(url: str, ready_event: asyncio.Event):
    """Background task to keep the MCP session alive in its own Task context."""
    try:
        async with AsyncExitStack() as stack:
            real = _expand_secrets(url)  # the placeholder form stays the key in mcp_state / mcp_servers.json
            if real.strip().startswith("{"):
                config = json.loads(real)
                adapter = MCPAdapter(config)
            else:
                adapter = MCPAdapter(real)
            await stack.enter_async_context(adapter)
            
            mcp_state["connections"][url] = {
                "adapter": adapter
            }
            ready_event.set()
            
            # Wait indefinitely until this task is cancelled (during disconnect)
            await asyncio.Event().wait()
    except asyncio.CancelledError:
        # Normal disconnect flow
        pass
    except Exception as e:
        print(f"MCP connection error for {_redact(url)}: {e}")
    finally:
        # Cleanup state if the connection drops or is closed
        if url in mcp_state["connections"]:
            del mcp_state["connections"][url]
        if url in mcp_state["tasks"]:
            del mcp_state["tasks"][url]

def validate_mcp_target(url: str) -> None:
    """Only http(s) MCP endpoints by default. A JSON config can describe a stdio server,
    i.e. a local command this backend would execute - that is remote code execution
    for anyone who can reach /api/settings/mcp, so it is opt-in."""
    target = (url or "").strip()
    if target.startswith("{"):
        if not settings.ALLOW_MCP_STDIO_CONFIG:
            raise ValueError("JSON/stdio MCP configs are disabled (set ALLOW_MCP_STDIO_CONFIG=true to allow).")
        return
    from urllib.parse import urlparse
    parsed = urlparse(target)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("MCP server must be an http(s) URL, e.g. http://127.0.0.1:8001/sse")


async def connect_mcp(url: str):
    validate_mcp_target(url)
    if url in mcp_state["connections"]:
        return # Already connected
        
    ready_event = asyncio.Event()
    task = asyncio.create_task(mcp_connection_worker(url, ready_event))
    mcp_state["tasks"][url] = task
    
    # Wait for the worker to initialize the session. Bounded: if the server is down
    # the worker exits without ever setting ready_event, which used to hang forever
    # (and blocked app startup when a saved MCP server was offline).
    waiter = asyncio.create_task(ready_event.wait())
    done, _ = await asyncio.wait({waiter, task}, timeout=15, return_when=asyncio.FIRST_COMPLETED)
    if waiter not in done:
        waiter.cancel()
        if not task.done():
            task.cancel()
        mcp_state["tasks"].pop(url, None)
        raise ConnectionError(f"MCP server {url} did not become ready")
    save_mcp_servers()

async def disconnect_mcp(url: str):
    if url in mcp_state["tasks"]:
        # Cancel the task. The task will catch CancelledError and exit the AsyncExitStack cleanly.
        mcp_state["tasks"][url].cancel()
        del mcp_state["tasks"][url]
        if url in mcp_state["connections"]:
            del mcp_state["connections"][url]
        save_mcp_servers()

@asynccontextmanager
async def lifespan(app: FastAPI):
    _install_log_redaction()
    # Connect to all saved servers on startup
    saved_servers = load_mcp_servers()
    for url in saved_servers:
        try:
            await connect_mcp(url)
        except Exception as e:
            print(f"Warning: Could not connect to MCP server {_redact(url)}: {e}")

    # Start the browser session idle reaper background worker
    from browser_tools import browser_session_reaper, close_browser
    reaper_task = asyncio.create_task(browser_session_reaper())

    yield

    # Cleanup background reaper & close all remaining browser instances on shutdown
    reaper_task.cancel()
    try:
        await close_browser()
    except Exception:
        pass

    # Cleanup all connections on shutdown
    for url, task in list(mcp_state["tasks"].items()):
        task.cancel()

app = FastAPI(
    title="Demo 5 - Single-Step API-Enabled Chatbot",
    description="Enterprise AI backend demonstrating tool/function calling with Pydantic validation.",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_origin_regex=r".*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request & Response Schemas ---

class MessageTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user question or request")
    session_id: str = Field(default="default_session", description="The session or thread ID for database memory")
    history: Optional[List[MessageTurn]] = Field(default=[], description="Deprecated frontend history")

class ResumeRequest(BaseModel):
    session_id: str
    action: str  # "approved" or "rejected"


class CitationItem(BaseModel):
    source: str
    page: int
    format: str
    snippet: str
    score: float





class KnowledgeSection(BaseModel):
    label: str
    content: str

class ChatResponse(BaseModel):
    route: str = "API"
    answer: str
    general_section: KnowledgeSection

class DocumentItem(BaseModel):
    doc_id: str
    filename: str
    format: str
    chunks_count: int
    pages_count: int
    status: Optional[str] = "indexed"

# --- REST API Endpoints ---

@app.get("/api/health")
async def health_check():
    """Returns system status."""
    return {
        "status": "healthy",
        "provider": settings.AI_PROVIDER,
        "default_model": settings.AI_DEFAULT_MODEL,
        "indexed_documents_count": 0,
        "total_indexed_chunks": 0,
    }

@app.get("/api/settings/mcp")
async def get_mcp_servers():
    return {"servers": list(mcp_state["connections"].keys())}

@app.post("/api/settings/mcp")
async def connect_mcp_endpoint(payload: dict):
    url = payload.get("url")
    if not url:
        raise HTTPException(400, "URL is required")
    try:
        await connect_mcp(url)
        return {"status": "success", "url": url}
    except ValueError as ve:
        raise HTTPException(400, str(ve))
    except Exception as e:
        raise HTTPException(500, f"Failed to connect to MCP Server at {url}: {str(e)}")

@app.delete("/api/settings/mcp")
async def disconnect_mcp_endpoint(payload: dict):
    url = payload.get("url")
    if not url:
        raise HTTPException(400, "URL is required")
    await disconnect_mcp(url)
    return {"status": "success", "url": url}

import json
import asyncio
from fastapi.responses import StreamingResponse

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Main Chat Interface:
    Routes the query through the LangGraph tool-calling graph.
    """
    if not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty.",
        )

    try:
        # Execute Workflow with DB Memory
        state_input = {
            "question": request.question.strip(),
            "session_id": request.session_id,
            "route": "api"
        }

        result = await mcp_graph_app.ainvoke(state_input)
        final_message = result["final_message"]

        return ChatResponse(
            route="API",
            answer=final_message,
            general_section=KnowledgeSection(
                label="AI Agent Response",
                content=final_message
            )
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing the request: {str(e)}",
        )

@app.post("/api/chat/stream")
async def chat_stream_endpoint(request: ChatRequest):
    """
    Real-Time SSE Streaming Chat Interface.
    (Simplified for API tool calling - just returns the final result at once)
    """
    if not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty.",
        )

    q = request.question.strip()
    session_id = request.session_id
    
    async def event_generator():
        _active_streams[session_id] = asyncio.current_task()
        try:
            state_input = {
                "question": q,
                "session_id": session_id,
                "route": "api"
            }

            async for event in mcp_graph_app.astream(state_input):
                if event["type"] == "stage":
                    # Send live tool/reasoning updates (image is the latest sandbox
                    # screenshot, if a browser tool was involved in this step)
                    yield _sse_stage(event)
                    await asyncio.sleep(0.01)

                elif event["type"] == "token":
                    # Live answer text as the model writes it
                    yield f"data: {json.dumps({'type': 'token', 'text': event['text']})}\n\n"

                elif event["type"] == "complete":
                    final_message = event["final_message"]
                    final_out = {
                        "route": "API",
                        "answer": final_message,
                        "general_section": {"label": "AI Agent Response", "content": final_message},
                        "usage": event.get("usage"),
                    }
                    yield f"data: {json.dumps({'type': 'complete', 'result': final_out})}\n\n"
                    
                elif event["type"] == "approval_needed":
                    yield f"data: {json.dumps({'type': 'approval_needed', 'data': event['data'], 'image': event.get('image')})}\n\n"

        except asyncio.CancelledError:
            # Emergency Stop cancelled this turn - tell the client plainly
            # instead of leaving the connection hanging, and do not re-raise
            # (this generator's work is intentionally done here).
            yield f"data: {json.dumps({'type': 'stopped'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
        finally:
            _active_streams.pop(session_id, None)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

def _sse_stage(event: dict) -> str:
    """Live activity event: label (friendly text), kind (tool/progress/narration/observe), tool name, screenshot."""
    payload = {"type": "stage", "stage": "reasoning", "label": event.get("label", ""),
               "kind": event.get("kind"), "tool": event.get("tool"), "image": event.get("image")}
    return f"data: {json.dumps(payload)}\n\n"


@app.post("/api/chat/resume")
async def chat_resume_endpoint(request: ResumeRequest):
    """
    Resumes a paused graph execution after user approval/rejection.
    """
    session_id = request.session_id
    action = request.action
    
    async def event_generator():
        _active_streams[session_id] = asyncio.current_task()
        try:
            async for event in mcp_graph_app.aresume(session_id, action):
                if event["type"] == "stage":
                    yield _sse_stage(event)
                    await asyncio.sleep(0.01)
                elif event["type"] == "token":
                    yield f"data: {json.dumps({'type': 'token', 'text': event['text']})}\n\n"
                elif event["type"] == "approval_needed":
                    # A second gated action after resuming needs its own approval card
                    yield f"data: {json.dumps({'type': 'approval_needed', 'data': event['data'], 'image': event.get('image')})}\n\n"
                elif event["type"] == "complete":
                    final_message = event["final_message"]
                    final_out = {
                        "route": "API",
                        "answer": final_message,
                        "general_section": {"label": "AI Agent Response", "content": final_message},
                        "usage": event.get("usage"),
                    }
                    yield f"data: {json.dumps({'type': 'complete', 'result': final_out})}\n\n"
        except asyncio.CancelledError:
            yield f"data: {json.dumps({'type': 'stopped'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
        finally:
            _active_streams.pop(session_id, None)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

@app.get("/api/chat/history/{session_id}")
async def get_chat_history(session_id: str):
    """Retrieve chat history for a given session."""
    history = mcp_graph_app.get_history(session_id)
    formatted_messages = []
    for msg in history.messages:
        if msg.type == "human":
            formatted_messages.append({"role": "user", "content": msg.content})
        elif msg.type == "ai" and msg.content:
            formatted_messages.append({
                "role": "assistant",
                "payload": {
                    "answer": msg.content,
                    "general_section": {"label": "AI Agent Response", "content": msg.content}
                }
            })
    return {"messages": formatted_messages}

@app.get("/api/admin/documents", response_model=List[DocumentItem])
async def list_documents():
    """Lists all documents currently indexed in ChromaDB."""
    docs = document_service.list_documents()
    return docs


@app.get("/api/admin/chunks")
async def list_all_stored_chunks(doc_id: Optional[str] = None):
    """
    Inspects raw chunk text, metadata, and chunk IDs stored inside ChromaDB.
    Optional query parameter `doc_id` to filter chunks for a specific document.
    """
    all_chunks = document_service.vector_store.get_all_chunks()
    
    if doc_id:
        all_chunks = [c for c in all_chunks if c.metadata.get("doc_id") == doc_id]

    chunks_data = []
    for i, c in enumerate(all_chunks, 1):
        chunks_data.append({
            "index": i,
            "chunk_id": c.metadata.get("chunk_id", f"chunk_{i}"),
            "doc_id": c.metadata.get("doc_id", "unknown"),
            "source": c.metadata.get("source", "unknown"),
            "page": c.metadata.get("page", 1),
            "format": c.metadata.get("format", "text"),
            "char_length": len(c.page_content),
            "content": c.page_content,
        })

    return {
        "total_chunks": len(chunks_data),
        "chunks": chunks_data,
    }



@app.post("/api/admin/documents", response_model=DocumentItem, status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)):
    """
    Admin Upload Endpoint:
    Accepts PDF, DOCX, CSV, or TXT files, extracts text, chunks, embeds into ChromaDB,
    and updates the BM25 index.
    """
    allowed_extensions = {".pdf", ".docx", ".doc", ".csv", ".txt", ".md"}
    ext = Path(file.filename).suffix.lower()

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Allowed formats: {', '.join(allowed_extensions)}",
        )

    # Save to temporary file for parsing
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        result = document_service.ingest_file(tmp_path, file.filename)
        return DocumentItem(**result)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to ingest document '{file.filename}': {str(e)}",
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


class UrlIngestRequest(BaseModel):
    url: str = Field(..., min_length=4, description="Public HTTP/HTTPS URL of webpage to index")


@app.post("/api/admin/url", response_model=DocumentItem, status_code=status.HTTP_201_CREATED)
async def ingest_url_endpoint(request: UrlIngestRequest):
    """
    Admin URL Ingest Endpoint:
    Safely fetches webpage with SSRF & malware protection, strips harmful scripts/payloads,
    chunks, embeds into ChromaDB, and syncs BM25 index.
    """
    if not request.url.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="URL cannot be empty.",
        )

    try:
        result = document_service.ingest_url(request.url.strip())
        return DocumentItem(**result)
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to index website content: {str(e)}",
        )



@app.delete("/api/admin/documents/{doc_id}")
async def delete_document(doc_id: str):
    """
    Admin Delete Endpoint:
    Purges all vector embeddings for the specified doc_id and re-indexes BM25.
    """
    success = document_service.delete_document(doc_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was not found.",
        )
    return {"status": "deleted", "doc_id": doc_id}


from browser_tools import (
    close_browser,
    emergency_stop,
    get_latest_screenshot_base64,
    get_current_url,
    get_manual_control_info,
    exit_manual_control,
    dispatch_click,
    dispatch_key,
    dispatch_scroll,
)
from fastapi import WebSocket, WebSocketDisconnect

# Tracks the asyncio Task actually running each session's agent turn (set by
# the SSE generators below), so Emergency Stop can cancel the agent itself -
# not just its browser. Without this, a stopped browser doesn't stop the
# agent loop, which can silently reopen a new sandbox on its very next tool
# call (e.g. a retried `navigate`), making Stop look like it didn't work.
_active_streams: Dict[str, asyncio.Task] = {}

@app.post("/api/kill")
async def kill_agent(session_id: str = "default_session"):
    """
    Emergency Kill Switch: cancels this session's in-flight agent turn (if
    any) and force-closes its sandbox browser, so the agent cannot keep
    acting or reopen a new sandbox after the user has stopped it.
    """
    task = _active_streams.get(session_id)
    if task and not task.done():
        task.cancel()
    await emergency_stop(session_id)
    return {"status": "success", "message": f"Emergency Stop: session {session_id} cancelled and sandbox closed."}


# --- Human takeover: input forwarding into the live sandbox -----------------
# While browser_tools.request_human_action() has put a session into manual
# control, these let the sandbox window in the chat UI forward the user's own
# mouse/keyboard directly into that session's headless page. Credentials
# never pass through the agent - they're typed straight into the real page.

@app.post("/api/sandbox/{session_id}/click")
async def sandbox_click(session_id: str, payload: dict):
    x, y = payload.get("x"), payload.get("y")
    if x is None or y is None:
        raise HTTPException(400, "x and y are required")
    ok = await dispatch_click(session_id, float(x), float(y))
    return {"status": "success" if ok else "no_active_sandbox"}


@app.post("/api/sandbox/{session_id}/key")
async def sandbox_key(session_id: str, payload: dict):
    key = payload.get("key")
    if not key:
        raise HTTPException(400, "key is required")
    ok = await dispatch_key(session_id, key)
    return {"status": "success" if ok else "no_active_sandbox"}


@app.post("/api/sandbox/{session_id}/scroll")
async def sandbox_scroll(session_id: str, payload: dict):
    delta_x = float(payload.get("deltaX", 0))
    delta_y = float(payload.get("deltaY", 0))
    ok = await dispatch_scroll(session_id, delta_x, delta_y)
    return {"status": "success" if ok else "no_active_sandbox"}


@app.post("/api/sandbox/{session_id}/resume")
async def sandbox_resume_control(session_id: str):
    """Called when the user clicks 'Resume agent' - hands control back."""
    await exit_manual_control(session_id)
    return {"status": "success"}


@app.websocket("/ws/sandbox/{session_id}")
@app.websocket("/demo7b/ws/sandbox/{session_id}")
async def sandbox_live_feed(websocket: WebSocket, session_id: str):
    """
    Live view for the "sandbox window": streams the agent's headless browser
    as a rolling sequence of JPEG screenshots while this session's sandbox is
    open, so the chat UI can show it the way ChatGPT's agent mode shows its
    browser sandbox, instead of only showing one still frame per tool call.
    Also carries manual-control state so the frontend knows when to show the
    "you're in control" banner and start forwarding input.
    """
    await websocket.accept()
    try:
        while True:
            image = await get_latest_screenshot_base64(session_id)
            url = await get_current_url(session_id)
            control = get_manual_control_info(session_id)
            # Active as soon as the browser is directed to a real webpage
            has_real_page = bool(url and url != "about:blank")
            await websocket.send_json({
                "type": "frame",
                "active": has_real_page,
                "image": image if has_real_page else None,
                "url": url if has_real_page else "",
                "manual_control": control["manual_control"] if has_real_page else False,
                "manual_control_reason": control["reason"] if has_real_page else "",
                "manual_control_details": control["details"] if has_real_page else "",
            })
            await asyncio.sleep(0.08)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=True)
