"""Idempotent ingestion: SHA-256 content-hash dedup + Qdrant upsert.

Re-running on unchanged files skips them; modified documents replace their
old vectors (delete-by-doc then upsert) leaving no orphans.
"""

import hashlib
import json
from pathlib import Path

from clauseguard.config import Settings, get_settings
from clauseguard.embeddings import Embedder, build_embedder
from clauseguard.ingestion.chunker import chunk_document
from clauseguard.ingestion.parser import parse_file
from clauseguard.ingestion.store import build_store
from clauseguard.telemetry.tracing import get_logger, get_tracer

log = get_logger("clauseguard.indexer")
tracer = get_tracer("clauseguard.indexer")


class Indexer:
    def __init__(self, settings: Settings | None = None, store=None, embedder: Embedder | None = None):
        self.settings = settings or get_settings()
        self.embedder = embedder or build_embedder(
            self.settings.embedder, self.settings.embedding_model, self.settings.embedding_dim)
        self.store = store or build_store(self.settings)
        self.manifest_path = self.settings.data_dir / "index_manifest.json"
        self.manifest: dict[str, str] = {}
        if self.manifest_path.exists():
            try:
                self.manifest = json.loads(self.manifest_path.read_text())
            except Exception:  # noqa: BLE001
                self.manifest = {}

    @staticmethod
    def file_hash(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _save_manifest(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2))

    def ingest_file(self, path: Path, force: bool = False) -> dict:
        with tracer.start_as_current_span("ingest.file") as span:
            fh = self.file_hash(path)
            if not force and self.manifest.get(path.name) == fh:
                return {"file": path.name, "status": "skipped_unchanged", "chunks": 0}
            doc = parse_file(path)
            chunks = chunk_document(doc, self.settings.child_chunk_tokens, self.settings.parent_chunk_tokens)
            if chunks:
                vecs = self.embedder.embed([c.text for c in chunks])
                for c, v in zip(chunks, vecs):
                    c.embedding = v
                doc_id = chunks[0].doc_id
                if hasattr(self.store, "delete_by_doc"):
                    self.store.delete_by_doc(doc_id)
                self.store.upsert(chunks)
            self.manifest[path.name] = fh
            self._save_manifest()
            span.set_attribute("chunks", len(chunks))
            log.info("ingested", extra={"extra_fields": {"file": path.name, "chunks": len(chunks)}})
            return {"file": path.name, "status": "indexed", "chunks": len(chunks)}

    def ingest_dir(self, data_dir: Path, force: bool = False) -> list[dict]:
        results = []
        for path in sorted(data_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".txt", ".pdf"}:
                results.append(self.ingest_file(path, force=force))
        return results


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="ClauseGuard ingestion")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    settings = get_settings()
    idx = Indexer(settings)
    data_dir = Path(args.data_dir) if args.data_dir else settings.raw_dir
    for r in idx.ingest_dir(data_dir):
        print(f"{r['file']}: {r['status']} ({r['chunks']} chunks)")
    print(f"total chunks in store: {idx.store.count() if hasattr(idx.store, 'count') else 'qdrant'}")


if __name__ == "__main__":
    main()
