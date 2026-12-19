"""FastAPI routes: /health /metrics /ingest /query /query/stream /documents."""

import asyncio
import json

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from clauseguard.api.schemas import HealthResponse, IngestRequest, QueryRequest, QueryResponse

router = APIRouter()


def _service(request: Request):
    return request.app.state.service


def _to_response(result) -> QueryResponse:
    return QueryResponse(
        query=result.query, answer=result.answer, abstained=result.abstained,
        confidence=result.confidence, citations=result.citations, chunks=result.chunks,
        hallucinated_citations=result.hallucinated_citations,
        citation_accuracy=result.citation_accuracy, cache_hit=result.cache_hit,
        provider=result.provider, model=result.model, prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens, latency_ms=result.latency_ms,
        stage_latency_ms=result.stage_latency_ms, filters=result.filters)


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    svc = _service(request)
    try:
        n_docs = len({c.doc_id for c in svc.store.all_chunks()})
    except Exception:  # noqa: BLE001
        n_docs = 0
    return HealthResponse(status="ok", documents_indexed=n_docs,
                          provider=svc.synthesizer.provider.name)


@router.get("/metrics")
def metrics_endpoint(request: Request):
    from clauseguard.telemetry.tracing import metrics

    return metrics.snapshot()


@router.post("/ingest")
async def ingest(request: Request, body: IngestRequest | None = None):
    svc = _service(request)
    force = body.force if body else False
    results = await asyncio.to_thread(svc.ingest_dir, None, force)
    return {"results": results}


@router.get("/documents")
def documents(request: Request):
    svc = _service(request)
    uploads = {u.get("doc_id"): u for u in svc.list_uploads()}
    seen: dict[str, dict] = {}
    for c in svc.store.all_chunks():
        entry = seen.setdefault(c.doc_id, {
            "doc_id": c.doc_id, "source_file": c.source_file,
            "effective_fy": c.effective_fy, "doc_type": c.doc_type, "status": c.status,
            "origin": "upload" if c.doc_id in uploads else "corpus"})
        if c.doc_id in uploads:
            meta = uploads[c.doc_id]
            entry["original_filename"] = meta.get("original_filename", "")
            entry["uploaded_at"] = meta.get("uploaded_at", "")
        entry["chunks"] = entry.get("chunks", 0) + 1
    return {"documents": sorted(seen.values(), key=lambda d: d["source_file"])}


@router.post("/documents/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    effective_fy: str = Form("2025-26"),
    doc_type: str = Form("manual"),
    status: str = Form("active"),
    title: str = Form(""),
):
    svc = _service(request)
    data = await file.read()
    try:
        result = await asyncio.to_thread(
            svc.upload_document, data, file.filename or "document",
            effective_fy=effective_fy, doc_type=doc_type, status=status, title=title)
    except ValueError as exc:
        msg = str(exc)
        code = 413 if "exceeds" in msg else 415 if "Unsupported" in msg else 400
        raise HTTPException(status_code=code, detail=msg) from exc
    return {"status": "indexed", **result}


@router.get("/documents/uploads")
def list_uploads(request: Request):
    return {"uploads": _service(request).list_uploads()}


@router.delete("/documents/{doc_id}")
async def delete_document(request: Request, doc_id: str):
    svc = _service(request)
    return await asyncio.to_thread(svc.delete_document, doc_id)


@router.post("/query", response_model=QueryResponse)
async def query(request: Request, body: QueryRequest):
    svc = _service(request)
    result = await asyncio.to_thread(svc.query, body.query, body.filters(), body.use_cache)
    return _to_response(result)


@router.post("/query/stream")
async def query_stream(request: Request, body: QueryRequest):
    svc = _service(request)

    async def events():
        queue: asyncio.Queue = asyncio.Queue()

        def produce():
            try:
                for kind, result in svc.query_stream(body.query, body.filters()):
                    asyncio.run_coroutine_threadsafe(queue.put((kind, result)), loop)
            except Exception as exc:  # pragma: no cover  # noqa: BLE001
                asyncio.run_coroutine_threadsafe(queue.put(("error", exc)), loop)

        loop = asyncio.get_running_loop()
        task = asyncio.create_task(asyncio.to_thread(produce))
        while True:
            kind, payload = await queue.get()
            if kind == "token":
                yield f"event: token\ndata: {json.dumps({'delta': payload.answer})}\n\n"
            elif kind == "done":
                yield f"event: meta\ndata: {_to_response(payload).model_dump_json()}\n\n"
                break
            elif kind == "error":
                yield f"event: error\ndata: {json.dumps({'error': str(payload)})}\n\n"
                break
        await task

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
