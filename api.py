import asyncio
import hmac
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import settings
from logger import logger, get_recent_metrics
from orchestrator import IndexingOrchestrator
from retrieval import RetrievalService
from generation import GenerationService

app = FastAPI(
    title="Aegis RAG API",
    description="REST API for a Document Q&A Retrieval-Augmented Generation pipeline.",
    version="1.1.0"
)

# Restrict CORS to configured origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Instantiate pipeline orchestrators
orchestrator = IndexingOrchestrator()
retrieval_service = RetrievalService(vector_store=orchestrator.vector_store)
generation_service = GenerationService()

# In-memory sliding-window rate limiter (per client IP, 60s window)
_rate_buckets = defaultdict(deque)

# Serialize FAISS/state mutations across real-time feeds and batch syncs
_index_lock = threading.Lock()
_sync_task: Optional[asyncio.Task] = None


async def _scheduled_sync_loop():
    interval_seconds = settings.SYNC_INTERVAL_MINUTES * 60
    logger.info(f"Scheduled batch auto-sync enabled (every {settings.SYNC_INTERVAL_MINUTES} min).")
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            with _index_lock:
                report = orchestrator.run_incremental_sync()
            logger.info(f"Scheduled batch sync completed: {report}")
        except Exception as e:
            logger.error(f"Scheduled batch sync failed: {e}", exc_info=True)


@app.on_event("startup")
async def start_background_sync():
    global _sync_task
    if settings.SYNC_INTERVAL_MINUTES > 0:
        _sync_task = asyncio.create_task(_scheduled_sync_loop())


@app.on_event("shutdown")
async def stop_background_sync():
    global _sync_task
    if _sync_task is not None:
        _sync_task.cancel()
        _sync_task = None


def verify_api_key(request: Request) -> None:
    """Enforces API key auth when BETA_API_KEY is configured."""
    expected = settings.BETA_API_KEY
    if not expected:
        return

    provided = request.headers.get("X-API-Key", "")
    if not provided:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            provided = auth_header[7:].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def check_rate_limit(request: Request) -> None:
    """Simple per-IP rate limiter (requests per minute)."""
    limit = settings.RATE_LIMIT_PER_MINUTE
    if limit <= 0:
        return

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = _rate_buckets[client_ip]

    while window and (now - window[0]) > 60.0:
        window.popleft()

    if len(window) >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit} requests/minute). Please slow down."
        )

    window.append(now)


def safe_document_path(filename: str) -> Path:
    """Prevents path traversal by restricting filenames to DOCUMENTS_DIR."""
    if not filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    clean_name = Path(filename).name
    if clean_name != filename or clean_name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    base_dir = settings.DOCUMENTS_DIR.resolve()
    target = (base_dir / clean_name).resolve()
    if target.parent != base_dir:
        raise HTTPException(status_code=400, detail="Invalid file path.")

    return target


def error_detail(prefix: str, exc: Exception) -> str:
    """Avoid leaking internal exception details in production."""
    if settings.ENV == "production":
        return f"{prefix}. Please try again or contact support."
    return f"{prefix}: {str(exc)}"


# Request/Response Schemas
class QueryRequest(BaseModel):
    query: str
    department: Optional[str] = None
    top_k: Optional[int] = settings.TOP_K


class QueryResponse(BaseModel):
    query: str
    answer: str
    confidence_check: str
    max_similarity_score: float
    context_used: List[dict]


class SyncResponse(BaseModel):
    status: str
    report: dict


class TextIngestRequest(BaseModel):
    source_name: str
    text: str
    department: str = "all"
    mode: str = "append"  # 'append' or 'replace'


@app.get("/health", tags=["Health"])
async def health_check():
    """Public health endpoint for load balancers and uptime monitors."""
    active_model = {
        "gemini": settings.GEMINI_MODEL,
        "anthropic": settings.ANTHROPIC_MODEL,
        "openai": settings.OPENAI_MODEL,
        "mock": "mock-local",
    }.get(generation_service.provider, "unknown")

    return {
        "status": "ok",
        "env": settings.ENV,
        "llm_provider": generation_service.provider,
        "llm_model": active_model,
        "auth_enabled": bool(settings.BETA_API_KEY),
        "sync_interval_minutes": settings.SYNC_INTERVAL_MINUTES,
        "total_indexed_chunks": len(orchestrator.vector_store.documents),
    }


@app.post(
    "/ingest/file",
    response_model=dict,
    tags=["Ingestion"],
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def upload_and_ingest_file(
    file: UploadFile = File(...),
    department: str = Form("all")
):
    """
    Upload a single document (PDF, TXT, DOCX), save it safely, and index its chunks.
    """
    file_path = safe_document_path(file.filename or "")
    ext = file_path.suffix.lower()
    if ext not in [".pdf", ".txt", ".docx"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: .pdf, .txt, .docx"
        )

    logger.info(f"Received file upload: {file_path.name} (Dept tag: {department})")
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    written = 0

    try:
        with open(file_path, "wb") as buffer:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB."
                    )
                buffer.write(chunk)

        with _index_lock:
            chunks_count = orchestrator.index_document(file_path, department)

            state = orchestrator.load_state()
            state[file_path.name] = {
                "hash": calculate_file_hash_proxy(file_path),
                "last_modified": file_path.stat().st_mtime,
                "chunks_count": chunks_count,
                "department": department
            }
            orchestrator.save_state(state)

        return {
            "status": "success",
            "filename": file_path.name,
            "chunks_indexed": chunks_count,
            "department": department
        }
    except HTTPException:
        if file_path.exists():
            file_path.unlink()
        raise
    except Exception as e:
        logger.error(f"Failed to ingest file {file_path.name}: {e}", exc_info=True)
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=error_detail("Ingestion failed", e))


@app.post(
    "/ingest/text",
    response_model=dict,
    tags=["Ingestion"],
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def ingest_text_record(payload: TextIngestRequest):
    """
    Real-time JSON/text feed endpoint. Push live notes, reports, or webhook payloads
    directly into the knowledge base so analysts can query them immediately.
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text content cannot be empty.")

    mode = payload.mode.lower()
    if mode not in {"append", "replace"}:
        raise HTTPException(status_code=400, detail="Invalid mode. Use 'append' or 'replace'.")

    source_name = payload.source_name.strip()
    if not source_name.lower().endswith(".txt"):
        source_name = f"{source_name}.txt"

    file_path = safe_document_path(source_name)
    department = payload.department.strip() or "all"

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if len(text.encode("utf-8")) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Text payload exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB."
        )

    try:
        with _index_lock:
            if mode == "append" and file_path.exists():
                existing = file_path.read_text(encoding="utf-8")
                combined = f"{existing.rstrip()}\n\n{text}\n"
            else:
                combined = f"{text}\n"

            file_path.write_text(combined, encoding="utf-8")
            chunks_count = orchestrator.index_document(file_path, department)

            state = orchestrator.load_state()
            state[file_path.name] = {
                "hash": calculate_file_hash_proxy(file_path),
                "last_modified": file_path.stat().st_mtime,
                "chunks_count": chunks_count,
                "department": department
            }
            orchestrator.save_state(state)

        return {
            "status": "success",
            "filename": file_path.name,
            "mode": mode,
            "chunks_indexed": chunks_count,
            "department": department
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to ingest text feed {file_path.name}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=error_detail("Text ingestion failed", e))


@app.post(
    "/ingest/sync",
    response_model=SyncResponse,
    tags=["Ingestion"],
    dependencies=[Depends(verify_api_key)],
)
async def trigger_incremental_sync():
    """Runs an incremental indexing pass over DOCUMENTS_DIR."""
    try:
        with _index_lock:
            report = orchestrator.run_incremental_sync()
        return {"status": "success", "report": report}
    except Exception as e:
        logger.error(f"Sync failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=error_detail("Sync failed", e))


@app.post(
    "/query",
    response_model=QueryResponse,
    tags=["RAG Query"],
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def query_rag_system(request: QueryRequest):
    """Query the RAG pipeline with grounding guardrails."""
    try:
        retrieved_chunks = retrieval_service.retrieve(
            query=request.query,
            top_k=request.top_k or settings.TOP_K,
            department=request.department
        )

        gen_result = generation_service.generate_response(
            query=request.query,
            retrieved_chunks=retrieved_chunks
        )

        return QueryResponse(
            query=request.query,
            answer=gen_result["answer"],
            confidence_check=gen_result["confidence_check"],
            max_similarity_score=gen_result["max_similarity_score"],
            context_used=[
                {
                    "text": c["text"],
                    "source_doc": c["metadata"]["source_doc"],
                    "page_number": c["metadata"]["page_number"],
                    "section": c["metadata"]["section"],
                    "department": c["metadata"].get("department", "all")
                }
                for c in gen_result["context_used"]
            ]
        )
    except Exception as e:
        logger.error(f"Query API failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=error_detail("Query failed", e))


@app.get(
    "/documents",
    tags=["Information"],
    dependencies=[Depends(verify_api_key)],
)
async def list_documents():
    """Returns list of all documents currently recorded in the indexer state."""
    state = orchestrator.load_state()
    docs = []
    for filename, info in state.items():
        docs.append({
            "filename": filename,
            "chunks_count": info.get("chunks_count", 0),
            "department": info.get("department", "all"),
            "last_modified": info.get("last_modified", 0)
        })
    return docs


@app.delete(
    "/documents/{filename}",
    tags=["Information"],
    dependencies=[Depends(verify_api_key)],
)
async def delete_document(filename: str):
    """Deletes a document safely from storage and removes all its chunks from the vector store."""
    file_path = safe_document_path(filename)

    if file_path.exists():
        file_path.unlink()

    try:
        orchestrator.vector_store.delete_document_chunks(file_path.name)
        state = orchestrator.load_state()
        if file_path.name in state:
            del state[file_path.name]
            orchestrator.save_state(state)
        return {"status": "success", "detail": f"Document '{file_path.name}' deleted from workspace and index."}
    except Exception as e:
        logger.error(f"Failed to delete document {file_path.name}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=error_detail("Deletion failed", e))


@app.get(
    "/metrics",
    tags=["Information"],
    dependencies=[Depends(verify_api_key)],
)
async def get_metrics():
    """Returns simulated CloudWatch metrics for latency, scores, and fallbacks."""
    raw_metrics = get_recent_metrics(limit=100)

    latencies = {
        "ingest": [],
        "chunk": [],
        "embed": [],
        "index": [],
        "retrieval": [],
        "generation": []
    }
    scores = []
    fallbacks = 0
    errors = 0

    for m in raw_metrics:
        name = m.get("metric_name", "")
        val = m.get("value", 0)

        if name.startswith("latency_stage_"):
            stage = name.replace("latency_stage_", "")
            if stage in latencies:
                latencies[stage].append(val)
        elif name == "latency_retrieval":
            latencies["retrieval"].append(val)
        elif name == "llm_generation_time_ms":
            latencies["generation"].append(val)
        elif name == "retrieval_highest_score":
            scores.append(val)
        elif name == "confidence_fallback_triggered":
            fallbacks += 1
        elif "error" in name or m.get("status") == "ERROR":
            errors += 1

    avg_latencies = {}
    for stage, vals in latencies.items():
        avg_latencies[stage] = sum(vals) / len(vals) if vals else 0.0

    return {
        "recent_logs": raw_metrics[:20],
        "aggregates": {
            "avg_latencies_ms": avg_latencies,
            "avg_similarity_score": sum(scores) / len(scores) if scores else 0.0,
            "confidence_fallbacks_count": fallbacks,
            "error_count": errors,
            "total_indexed_chunks": len(orchestrator.vector_store.documents)
        }
    }


def calculate_file_hash_proxy(file_path: Path) -> str:
    """Helper method import proxy to avoid circular dependency."""
    from ingestion import calculate_file_hash
    return calculate_file_hash(file_path)


# Serve Frontend static directory if it exists
FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    @app.get("/")
    async def redirect_to_frontend():
        return FileResponse(FRONTEND_DIR / "index.html")

    @app.get("/guide", include_in_schema=False)
    async def serve_docs_guide():
        return FileResponse(FRONTEND_DIR / "guide.html")
