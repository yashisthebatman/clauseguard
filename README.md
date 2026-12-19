# ClauseGuard — Temporally-Aware Indian Tax & GST Compliance Copilot

A production-grade RAG system for Indian Income Tax & GST documents (Finance Acts, CBDT/CBIC circulars, notifications) built around the four failure modes of naive "chat with PDF":

1. **Layout & tables** — Docling-first parsing keeps multi-column slab/rate tables intact as Markdown; parent–child chunking never splits a table row without repeating its header.
2. **Exact statutory recall** — dense + BM25 sparse vectors fused with Reciprocal Rank Fusion, so `Section 115BAC`, `Rule 36(4)`, `Notification No. 12/2017-CT` are found by the sparse leg even when embeddings blur them.
3. **Temporal versioning** — hard payload filters on `effective_fy`, `doc_type`, `status` (`active`/`superseded`); an FY 2025–26 query can never silently cite FY 2023–24 rules.
4. **Grounded citations & forced abstention** — a post-generation verifier checks every `[source | section | p.X]` citation against retrieved chunks and strips hallucinated ones; a dual confidence gate (rerank score + IDF-weighted token coverage) refuses to guess when evidence is absent.

## Screenshots

The query console with financial-year and law-status filters (2026–27 official documents are in the index alongside the curated corpus):

![ClauseGuard console — ask with citations, FY and status filters](docs/screenshots/01-console.png)

A grounded answer on the statute sheet: every claim carries a verified citation chip, and the meta strip reports confidence, latency, tokens, and citation validity (2/2 verified here):

![Cited answer with verified citations and telemetry strip](docs/screenshots/02-answered.png)

The retrieval inspector: per-chunk rerank / BM25 / dense / RRF scores with FY, status, type, and page tags — clicking a citation in the answer highlights its source passage here:

![Retrieval inspector with per-leg scores and metadata tags](docs/screenshots/03-inspector.png)

Forced abstention: no passage in the corpus covers Section 115BBH crypto taxation, so ClauseGuard refuses — stamped, with the (insufficient) retrieved passages still inspectable below:

![Forced abstention with NO ANSWER IN SOURCES stamp](docs/screenshots/04-abstention.png)

## Measured results (real runs, not aspirational)

Four-config ablation over the 20-question golden dataset (`make eval-ablations`), offline stub provider + hashing embedder, 4-document sample corpus:

| config | Recall@5 | MRR | NDCG@5 | Citation Acc. | Abstention Acc. | Faithfulness* | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| A — fixed-size chunking, dense only | 0.824 | 0.784 | 0.794 | 1.000 | 0.950 | 0.941 | 1.32 | 2.92 |
| B — structural chunking, dense only | 0.838 | 0.882 | 0.800 | 1.000 | 1.000 | 0.941 | 1.21 | 1.61 |
| C — structural + hybrid (BM25+dense, RRF) | 0.868 | 0.971 | 0.878 | 1.000 | 0.950 | 0.941 | 1.88 | 2.33 |
| **D — full pipeline (+ temporal filter, reranker, parent–child, coverage gate)** | **0.927** | **1.000** | **0.939** | **1.000** | **1.000** | **0.941** | 1.71 | 2.43 |

\*Deterministic proxy = mean(citation validity, expected-keyword grounding). RAGAS LLM-judged metrics are opt-in (`CLAUSEGUARD_USE_RAGAS=1`, requires a judge LLM) and are never fabricated. Latencies above are in-memory/stub numbers — with a real LLM provider, generation latency dominates and is reported per-query in `/metrics`.

Headline: **Recall@5 0.82 → 0.93 and MRR 0.78 → 1.00 from baseline to full pipeline** on the bundled corpus; swapping in `bge-m3` embeddings + a cross-encoder reranker + a real LLM is a config change, not a rewrite.

## Data provenance — official sources

The corpus combines (a) four curated extracts in `data/raw/` distilled from the Finance Acts/CBIC notifications (used as the deterministic eval corpus) with (b) **real PDFs fetched from official `.gov.in` sources** into `data/raw_official/` via `make fetch-official` (manifest: [`data/sources.yaml`](data/sources.yaml); every URL verified live, downloads SHA-256-locked in `data/raw_official/manifest_lock.json`, PDFs themselves git-ignored):

| Document | Publisher | FY | Chunks |
|---|---|---|---|
| Finance Bill, 2026 (232 pp.) | Ministry of Finance / Budget Division | 2026–27 | 373 |
| Memorandum to the Finance Bill, 2026 (100 pp.) | Ministry of Finance / Budget Division | 2026–27 | 167 |
| Budget Speech 2026 (65 pp.) | Ministry of Finance / Budget Division | 2026–27 | 71 |
| PIB release — 56th GST Council recommendations (117 pp.) | GST Council Secretariat / PIB | 2025–26 | 129 |
| FAQs on GST rate rationalisation | GST Council Secretariat | 2025–26 | 20 |
| FAQs — 57th GST Council meeting | GST Council Secretariat | 2026–27 | 66 |

**Cleaning pipeline** (`src/clauseguard/ingestion/cleaning.py`, applied to every parsed document, stats recorded per document): NFKC unicode normalisation, running header/footer removal (digit-normalised lines repeated across ≥40% of pages), standalone page-number removal, watermark-line removal, hyphenation joins across line breaks, blank-line/space collapsing — tables and headings are never touched. Measured on the official PDFs: 1,362 header/footer lines and 1,663 page-number lines removed, 199 hyphen-joins, ~5% character reduction. Each fetched PDF carries a `.meta.json` sidecar (doc_id, publisher, `effective_fy`, `doc_type`, `status`, source URL) that the parser merges over its defaults — this is how scanned gazette PDFs get correct temporal metadata. Plain-text PDF extraction also gets a conservative heading heuristic (`Section …` / ALL-CAPS lines after blank lines) so statutory sections stay separated without Docling.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        P[PDF / MD] -->|Docling, PyMuPDF fallback| EL[Elements: hierarchy, tables, pages]
        EL --> CH[Parent-child chunker<br/>tables preserved]
        CH --> IX[Indexer<br/>SHA-256 dedup, idempotent upsert]
        IX --> QD[(Qdrant<br/>dense + BM25 sparse vectors)]
    end
    subgraph Query
        Q[Question + FY/status filters] --> RET[Hybrid retrieve<br/>dense + BM25, RRF fusion]
        RET --> RR[Rerank top-30 → top-5]
        RR --> GATE{Confidence gate<br/>rerank + IDF coverage}
        GATE -->|pass| GEN[Provider-agnostic LLM<br/>stub / OpenAI / Gemini / Ollama]
        GATE -->|fail| ABS[Structured abstention]
        GEN --> VER[Citation verifier<br/>strip hallucinated cites]
        ABS --> SSE[SSE stream + meta]
        VER --> SSE
    end
    QD --> RET
    subgraph Eval
        GOLD[(data/eval/golden_dataset.jsonl)] --> ABL[Ablations A–D]
        ABL --> GATE2[CI gate<br/>eval/thresholds.json]
    end
```

Stages are individually traced (OpenTelemetry spans: parse → embed → hybrid search → RRF → rerank → generate → verify) and timed into the `/metrics` registry (p50/p95 per stage, token usage, cache hit rate, abstention rate).

## Quickstart

```bash
pip install -e ".[dev,pdf]"        # core; extras: parsing (Docling), embeddings, eval (RAGAS)
cp .env.example .env               # defaults run fully offline (stub LLM + hashing embedder)
make fetch-official                 # download the 6 official gov PDFs (SHA-256 locked, idempotent)
make serve                          # http://localhost:8000  (UI at /, API docs at /docs)
make ingest                         # (re-)index data/raw (+ data/raw_official if present); auto-runs on first serve if store is empty
make test                           # 30 tests: chunking/tables, cleaning, RRF, verifier, cache scoping, temporal filtering, API
make eval-ablations                 # 4-config benchmark → eval/results.md
make gate                           # CI quality gate vs eval/thresholds.json (exit 1 on regression)
docker compose up -d                # production: api + real Qdrant server (+ redis profile for cache)
```

Without Docker, Qdrant runs in `:memory:` mode with the identical API — the whole system (including `make eval-ablations`) works offline with zero API keys. The default `stub` LLM is extractive by design: it only emits sentences copied verbatim from retrieved passages, each with a citation, so offline mode provably cannot invent facts.

## Configuration (`CLAUSEGUARD_*` env vars, see `.env.example`)

| Setting | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `stub` | `openai` / `gemini` / `ollama` adapters with retries, backoff, token accounting |
| `EMBEDDER` | `hashing` | `sentence-transformers` for `BAAI/bge-m3` etc. |
| `RERANKER` | `lexical` | `cross-encoder` for `BAAI/bge-reranker-v2-m3` |
| `QDRANT_MODE` | `auto` | `server` (Docker) or `memory` (in-process) |
| `MIN_RERANK_SCORE` / `MIN_COVERAGE` | `0.18` / `0.35` | dual abstention gate; tune per corpus, measure with `make eval` |

To add more official documents: append an entry to `data/sources.yaml`, run `make fetch-official` (the script writes the PDF + `.meta.json` sidecar + lock entry), then `make ingest`. For ad-hoc PDFs, drop the file in `data/raw/` with a sibling `<file>.meta.json` sidecar carrying `effective_fy`/`doc_type`/`status`.

## API

`GET /health` · `GET /metrics` · `GET /documents` · `POST /ingest` · `POST /query` · `POST /query/stream` (SSE: `token` events then a final `meta` event with verified citations, per-leg retrieval/rerank scores, latencies, token counts, cache status).

## Evaluation dataset

`data/eval/golden_dataset.jsonl` — 20 questions across exact lookup, table reasoning, temporal conflict (FY 2024–25 vs 2025–26), multi-hop synthesis, and unanswerable/abstention cases, schema-validated by `python -m eval.dataset_builder`. Extend by appending JSONL entries with `relevant_sections`/`relevant_doc_ids` ground truth.

## Design decisions & trade-offs

- **Hybrid + rerank over dense-only:** config C→D and B→C rows above are the measured version of this claim; BM25's exact-token leg plus an IDF-weighted coverage gate also powers abstention on topically-adjacent-but-unanswerable queries (e.g. "GST rate on petrol" — passage found, distinctive tokens absent, abstain).
- **Parent–child chunking:** children (~400 tokens) are indexed for precision; parents (~1,200 tokens) are what the LLM sees, so slab tables arrive with their section context intact. Cross-year comparison questions spread tokens across passages, so coverage is measured over the *union* of reranked passages, not the top-1.
- **Python-side RRF over Qdrant-native fusion:** identical math, but per-leg scores stay visible for the inspector UI; the Qdrant path still uses native dense+sparse prefetches (server-side RRF) with scores backfilled per leg.
- **Offline-first defaults:** hashing embedder + lexical reranker + extractive stub make CI and demos free and deterministic; every component has a real-model adapter behind the same interface.

### Known failure modes

- Hashing embeddings have no synonymy (paraphrase-heavy queries need `bge-m3`); the lexical reranker is a heuristic, not a cross-encoder — enable `cross-encoder` for production corpora.
- The stub LLM answers extractively; multi-hop arithmetic (e.g. computing tax from slabs) needs a real provider — the retrieval/verification layers are provider-agnostic.
- Docling (the `[parsing]` extra) gives richer PDF structure than the PyMuPDF fallback — table detection and heading hierarchy on official PDFs improve materially with it installed; without it, the parser relies on the heading heuristic documented above.
- The ablation corpus is small (4 curated documents / 20 questions; the 6 official PDFs are ingested and queryable but not part of the golden relevance set): treat those numbers as pipeline-relative evidence, not absolute quality claims. Grow the golden set against the official corpus before quoting numbers externally.

## Repository layout

```
src/clauseguard/   config · embeddings · pipeline (cache→retrieve→rerank→gate→generate→verify)
  ingestion/       parser (Docling/fallback + sidecars) · cleaning · chunker (parent-child, table-safe) · indexer · store (Qdrant)
  retrieval/       hybrid (BM25+dense+RRF) · reranker · metadata-scoped cache
  generation/      prompts (versioned) · synthesizer (provider adapters + stub) · verifier
  api/             FastAPI routes, schemas, SSE streaming
  telemetry/       JSON logging, OTel spans, /metrics registry
scripts/           fetch_official.py (SHA-256-locked .gov.in downloads)
eval/              ir_metrics · rag_eval · ablations · gate · thresholds.json
frontend/          single-page UI (answer sheet + retrieval inspector)
docs/screenshots/  README screenshots captured from the live app
data/              sources.yaml (official manifest) · raw/ (curated extracts) · raw_official/ (fetched PDFs, git-ignored; manifest_lock.json committed) · eval/golden_dataset.jsonl
tests/             unit + integration (30 tests; unit suite needs no network/LLM)
```
