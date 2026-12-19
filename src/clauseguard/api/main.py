"""FastAPI app: lifespan wiring, CORS, frontend hosting, router mounting."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from clauseguard import __version__
from clauseguard.api.routes import router
from clauseguard.config import PROJECT_ROOT, get_settings
from clauseguard.pipeline import ClauseGuardService
from clauseguard.telemetry.tracing import get_logger

log = get_logger("clauseguard.api")

FRONTEND_DIR = PROJECT_ROOT / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.getLogger().setLevel(settings.log_level)
    service = ClauseGuardService(settings)
    app.state.service = service
    if not service.has_documents():
        log.info("store empty — auto-ingesting %s", settings.raw_dir)
        try:
            results = service.ingest_dir()
            log.info("auto-ingest complete: %s", results)
        except Exception as exc:  # pragma: no cover  # noqa: BLE001
            log.warning("auto-ingest failed: %s", exc)
    else:
        service.retriever._bm25_dirty = True
    yield


app = FastAPI(title="ClauseGuard", version=__version__, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router)


@app.get("/")
def root():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"service": "ClauseGuard", "docs": "/docs"}


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def main() -> None:
    import uvicorn

    uvicorn.run("clauseguard.api.main:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
