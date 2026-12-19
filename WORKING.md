# ClauseGuard — Complete Working Guide

*For a new user: what this app is, how every part works, how to run it, how to add documents, how the evaluation works, and what its known limits are. For measured benchmark numbers and the architecture summary, see [`README.md`](README.md).*

---

## 1. What ClauseGuard is

ClauseGuard answers Indian Income Tax and GST questions **only from documents you give it** — Finance Acts, CBDT/CBIC circulars and notifications, GST Council releases, and any PDFs/Markdown/text files you upload yourself. It was built for documents where generic "chat with your PDF" tools fail:

1. **Multi-column tables** (tax slabs, GST rates) that naive splitters shred.
2. **Exact references** (`Section 115BAC`, `Rule 36(4)`, `Notification No. 9/2025`) that pure semantic search blurs.
3. **Rules that change every financial year** — an FY 2025–26 answer must never silently cite FY 2023–24 law.
4. **High-stakes answers** — when the evidence isn't there, the app must say *"I cannot answer from the provided sources"* instead of inventing a rate.

Every factual claim in an answer carries a citation chip like `Section 87A — Rebate up to ₹12,00,000 · p.5`. Clicking a chip jumps to the exact passage it came from in the inspector, which shows the per-retriever scores (rerank, BM25, dense, RRF) and metadata tags for every retrieved chunk. If citations can't be verified against retrieved passages, they are stripped before you see them.

Out of the box it runs **fully offline with zero API keys**: a deterministic extractive "stub" LLM answers by quoting retrieved sentences verbatim with citations, so it provably cannot invent facts. Plug in OpenAI/Gemini/Ollama via environment variables for generative answers — retrieval, gating, and verification stay identical.

## 2. Quick start

```bash
pip install -e ".[dev,pdf]"     # core deps (fastembed extra: pip install -e ".[fastembed]")
cp .env.example .env            # optional — defaults already run offline
make fetch-official             # download 6 official .gov.in PDFs (idempotent, SHA-256 locked)
make serve                      # http://localhost:8000  (UI at /, API docs at /docs)
```

First start auto-indexes everything in `data/raw/`, `data/raw_official/` (if fetched) and `data/uploads/` (your uploads) — about 850 chunks in a few seconds. No Docker needed: the vector store runs in-memory with the same API as the production Qdrant server (`docker compose up` for the real thing).

**Asking a question:** type it (or click an example — examples also set sensible FY/status filters), optionally narrow by **financial year / law status / document type**, then **Ask with citations** (or `Ctrl+Enter`). The answer streams onto the paper sheet; the inspector below fills with the passages used.

## 3. Architecture at a glance

```mermaid
flowchart LR
    subgraph Ingest["Ingestion (offline / on upload)"]
        F[PDF / MD / TXT] --> P[Parser<br/>Docling → PyMuPDF fallback]
        P --> C[Cleaning<br/>headers, hyphenation, unicode]
        C --> CH[Parent–child chunker<br/>tables preserved]
        CH --> IX[Indexer<br/>embed + idempotent upsert]
        IX --> QD[(Qdrant<br/>dense + BM25 sparse)]
    end
    subgraph Query["Query (per question)"]
        Q[Question + FY/status filters] --> CA{Cache?}
        CA -->|hit| ANS
        CA -->|miss| RET[Hybrid retrieve<br/>dense + BM25 → RRF fusion]
        RET --> RR[Rerank top-30 → top-5]
        RR --> GT{Confidence gate<br/>rerank ∪ coverage}
        GT -->|pass| GEN[LLM synthesis<br/>grounded prompt]
        GT -->|fail| ABS[Structured abstention]
        GEN --> VE[Citation verifier]
        VE --> ANS[Answer + citations]
        ABS --> ANS
    end
    QD --> RET
```

Every stage is timed and traced (OpenTelemetry spans parse → embed → search → RRF → rerank → generate → verify; structured JSON logs; `/metrics` exposes p50/p95 latency per stage, token counts, cache hit rate, abstention rate).

## 4. How documents get in (and stay correct)

### 4.1 The three corpora

| Location | What it is | Tracked in git? |
|---|---|---|
| `data/raw/` | 4 curated Markdown extracts (Finance Act 2024 **superseded**, Finance Act 2025, GST rationalisation 2025, CBDT TDS circular) | Yes — the deterministic eval corpus |
| `data/raw_official/` | 6 real PDFs fetched by `scripts/fetch_official.py` from `indiabudget.gov.in` / `gstcouncil.gov.in` (manifest: `data/sources.yaml`, hashes: `manifest_lock.json`) | PDFs **no** (re-fetch with `make fetch-official`); manifest + lockfile **yes** |
| `data/uploads/` | Your uploads via the UI or `POST /documents/upload` | No — yours, stored locally |

On boot, if the store is empty, all three are indexed. Re-running ingestion is safe: files are SHA-256-hashed; unchanged files are skipped, changed files replace their vectors (delete-by-doc, then upsert) so no orphan chunks remain.

### 4.2 Parsing

PDFs go through **Docling** when installed (`pip install -e ".[parsing]"`) — layout-aware, keeps tables as Markdown, preserves hierarchy — and fall back to **PyMuPDF** page text otherwise. Markdown/text sources use the same structural splitter. Elements carry page numbers and section headings; plain-text PDF extraction additionally uses a conservative heading heuristic (short `Section …` / ALL-CAPS lines after blank lines start new sections).

### 4.3 Cleaning (`src/clauseguard/ingestion/cleaning.py`)

Raw gazette extraction is filthy. Before chunking, every document is cleaned (stats recorded per document in its parse metadata):

- **Running headers/footers removed** — lines repeated (digits-normalised, so "Page 42" matches "Page 43") on ≥40% of pages.
- **Standalone page-number lines removed.**
- **Hyphenation joined** across line breaks (`ratifi-\ncation` → `ratification`).
- **Watermark junk lines removed** (near-constant-character lines).
- **Unicode normalised** (NFKC; ligatures), blank lines/double spaces collapsed.

Measured on the bundled official PDFs: 2,062 header/footer lines + 1,662 page-number lines removed, 199 hyphen-joins. Tables and headings are never removed.

### 4.4 Metadata sidecars — how PDFs know their financial year

A PDF alone doesn't say "I am FY 2025–26, active, a notification". Each fetched/uploaded file gets a sibling `<file>.meta.json` sidecar:

```json
{ "doc_id": "gst-rate-rationalisation-faq", "effective_fy": "2025-26",
  "doc_type": "notification", "status": "active",
  "publisher": "GST Council Secretariat", "source_url": "https://..." }
```

The parser merges sidecar metadata over its defaults. Every chunk then carries: `doc_id`, `source_file`, `page_number`, `section_ref`, `effective_fy`, `doc_type`, `status` (`active`|`superseded`), `chunk_type` (`text`|`table`), `content_hash`. **These fields are the temporal-filter contract** — retrieval hard-filters on them.

### 4.5 Chunking: parent–child (hierarchical)

- **Child chunks** (~400 tokens) are indexed — small enough for precise retrieval.
- Each child links to a **parent** (~1,200 tokens, its section bucket); at answer time the parent text is what the LLM sees, so a slab table arrives with its section context.
- **Tables are never split mid-row**; oversized tables split on row boundaries with the header row repeated on every piece.
- Child IDs use a per-document global counter (unique by construction) — an early version keyed IDs by parent+index and silently overwrote vectors on large PDFs; real gazette PDFs exposed it (41,921 "chunks" → 551 stored). Lesson recorded in git history.

### 4.6 Uploading your own documents

In the UI's **"Add your own document"** panel (or `POST /documents/upload`):

- PDF (must start with `%PDF`), Markdown, or text, ≤ 25 MB. `.exe`/empty/oversized/garbage files are rejected with clear 4xx errors (tested: 400/413/415, never 500).
- Tag it with **financial year**, **type**, **status** — these become its filters. Tag carefully: an FY 2024–25 document marked active will be cited for FY 2025–26 queries if you also select that year... no — filters are conjunctive: each query's FY/status must match the document's tags exactly.
- Files are stored under `data/uploads/` with hash-prefixed names (path-traversal filenames are sanitised), indexed immediately, listed under "My documents" with a **Delete** button that removes both files and vectors.
- Uploads survive restarts (re-indexed from disk on boot).

## 5. How a question becomes an answer

### 5.1 Filters first

The FY/status/doc-type selectors become **hard payload filters** in the vector search — not post-filters. Defaults encode correctness: status defaults to `active` (superseded law is never cited unless you explicitly ask for it or pick "Include superseded"); FY defaults to 2025–26 in the UI. The cache key includes the resolved filters, so a cached FY 2024–25 answer can never leak into an FY 2025–26 query.

### 5.2 Hybrid retrieval + RRF fusion

Both legs run in parallel over the filtered candidate set:

- **Dense leg** — embedding cosine similarity (default: deterministic hashing embedder, offline; `fastembed`/`sentence-transformers` adapters for bge-class models).
- **Sparse leg** — BM25 over chunk text, with an exact-phrase/section-number bonus. This is what finds `Section 115BAC` or `Rule 36(4)` reliably; dense embeddings blur rare tokens.

The two ranked lists are fused with **Reciprocal Rank Fusion**: each chunk scores `Σ 1/(60 + rank)` across legs. RRF needs no score calibration between BM25 units and cosines.

### 5.3 Reranking

Top-30 fused candidates go to a reranker → top-5:

- **Lexical reranker (default)** — query-term coverage (stopword/domain-word aware), exact section-number bonus, phrase bonus, BM25 component; normalised to [0, 1].
- **Cross-encoder rerankers** (`fastembed` bge-reranker-base / sentence-transformers) — score the **child chunk text** (scoring the 1,200-token parent dilutes relevance); scores are unbounded logits, so `CLAUSEGUARD_MIN_RERANK_SCORE` must be tuned per model (0 is a sane start; our measurements used 0).

Top-5 children are then expanded to their deduplicated parents for the prompt.

### 5.4 The confidence gate (forced abstention) — the heart of the system

Two independent checks, both must pass, else the app abstains *without calling the LLM*:

1. **Rerank score ≥ `MIN_RERANK_SCORE`** (default 0.18 lexical).
2. **IDF-weighted token coverage ≥ `MIN_COVERAGE`** (default 0.35), computed over the *union* of reranked passages: what fraction of the query's discriminating (inverse-document-frequency weighted) words appear anywhere in the evidence. Words absent from the whole corpus get maximum IDF.

Worked examples from the test suite:

- *"GST rate on petrol?"* — GST-rate passages are topically adjacent and score well on rerank, but `petrol`/`diesel`/`petroleum` appear **nowhere** in the corpus → coverage ≈ 0.19 → **abstain**. Correct: petrol is outside GST and the corpus doesn't say so.
- *"Compare the nil slab in FY 2024–25 vs FY 2025–26"* — no single passage contains both years' tokens, but the union does → passes (coverage is measured over the union precisely for cross-year/multi-hop questions).
- *"Tax rate on cryptocurrency under Section 115BBH?"* — nothing relevant retrieved → **abstain**, stamped `NO ANSWER IN SOURCES`, with the weak passages still inspectable.

The abstention answer states what is missing and which filters were applied, so you can widen FY/status or upload the missing document.

### 5.5 Generation

A versioned system prompt (`clauseguard-grounded-v3`) instructs: answer only from `<context>` blocks; cite every claim as `[source_file | section_ref | p.X]`; abstain explicitly when evidence is absent/conflicting; never mix FYs silently. Providers:

- **`stub` (default, offline)** — extractive: emits only sentences/tables copied verbatim from retrieved parents, each block with its citation; prose lines need ≥2 discriminating-token overlaps (after light stemming) so single-word coincidences can't fabricate claims; table blocks pass through intact (retrieval already vetted them). It cannot do arithmetic synthesis — e.g. computing tax from slabs needs a real LLM.
- **openai / gemini / ollama** — HTTP adapters with timeouts, exponential-backoff retries, structured token/cost accounting. Configure via `CLAUSEGUARD_LLM_PROVIDER`, `..._MODEL`, API-key env vars.

Responses stream over SSE (`POST /query/stream`): `token` events as text arrives, then a final `meta` event with verified citations, per-leg scores, stage latencies, tokens, cache status. `POST /query` returns the same as one JSON document.

### 5.6 Citation verification

Every `[...]` citation in the generated answer is parsed and checked against the retrieved chunks (source + section + page; page-insensitive section match allowed). Unverifiable citations are stripped and counted (`hallucinated_citations` in the meta strip; UI marks them struck-through if shown). In all measured runs, citation accuracy is 1.000 — the verifier plus grounded prompting keeps it there; if you see stripping happen, your LLM provider is improvising.

### 5.7 Caching

Successful (non-abstention) answers are cached under `sha256(query + fy + doc_type + status)` with a TTL (default 1 h; Redis when `CLAUSEGUARD_REDIS_URL` is set, in-process otherwise). The meta strip shows `cache hit/miss`. Cache never crosses filter scopes.

## 6. The interface, control by control

- **Question box** — 3–2000 chars (counter bottom-right); `Ctrl+Enter` asks.
- **Financial year** — 2026–27 / 2025–26 / 2024–25 / All years. Hard filter; "All" is only safe for deliberate cross-year comparisons.
- **Law status** — Active law (default) / Include superseded / Superseded only.
- **Document type** — Finance Act / CBDT circular / GST notification filters; "My document" uploads carry type `manual` (visible under "All documents"; set the type at upload time to match a filter if you want it there).
- **Example chips** — one click fills the question *and* sets the right filters (try the FY 2024–25 one: it switches to Superseded automatically).
- **Answer sheet** — the paper panel with the red margin rule. Green chips are verified citations; click one to highlight its passage below. A red rotated stamp means abstention.
- **Meta strip** — confidence (post-gate), latency, provider, cache, tokens, verified-citation count, abstention/hallucination warnings.
- **Retrieval inspector** — ranked passages with tags (FY, status, type, page, source file) and four score bars: **rerank** (final judge), **BM25** (exact-token leg), **dense** (semantic leg), **RRF** (fused rank). Comparing BM25 vs dense on a query is the fastest way to see why hybrid exists.
- **Add your own document** — file picker (shows chosen name), FY/type/status tags, upload, then your documents list with Delete. Uploads are stored on this machine only.

## 7. Evaluation — how quality is measured, not vibed

### 7.1 Golden dataset (`data/eval/golden_dataset.jsonl`, 46 questions)

Each entry: `question`, `category`, filters (`effective_fy`, `doc_type`, `status`), `answerable`, ground-truth `relevant_sections`/`relevant_doc_ids`, and `expected_answer_keywords`. Categories: exact lookup (13), table reasoning (7), temporal conflict (7), multi-hop (7 + 6 paraphrase-style), unanswerable (6 — must trigger abstention). Validate additions with `python -m eval.dataset_builder`.

### 7.2 Metrics

Retrieval (deterministic, vs gold sections): **Recall@5** (fraction of gold chunks found in top-5), **MRR** (reciprocal rank of first gold chunk), **NDCG@5** (rank-weighted quality). Generation: **citation accuracy** (verifier-backed), **abstention accuracy** (abstain/answer decision vs gold), **faithfulness\*** — an explicitly-labelled deterministic proxy (mean of citation validity and expected-keyword grounding) used when no judge LLM is configured; RAGAS is opt-in (`CLAUSEGUARD_USE_RAGAS=1`) and never faked.

### 7.3 Ablations and the CI gate

`make eval-ablations` runs four configs and writes `eval/results.md`: **A** fixed chunking + dense-only · **B** structural + dense · **C** structural + hybrid · **D** full pipeline (+temporal filters, reranker, parent–child, coverage gate). `make gate` exits non-zero if D drops below `eval/thresholds.json`; GitHub Actions runs tests + ablations + gate on every push.

Measured on the 46-question set (hashing/lexical defaults): **A→D Recall@5 0.775→0.942, MRR 0.746→1.000, NDCG 0.751→0.948**, citation accuracy 1.000 throughout, D abstention accuracy 0.935. The same harness with real ONNX models (bge-small-en-v1.5 + bge-reranker-base) measures D at Recall@5 0.925 / MRR 0.963 / NDCG 0.913, abstention 0.913, at ~1,100 ms p50 CPU latency (vs ~1 ms lexical). Honest read: on this small, exact-token-dense corpus the lexical stack matches/beats the semantic one and is 1000× faster; semantic models earn their keep on large paraphrase-heavy corpora. Length calibration matters either way — cross-encoder logit thresholds are model-specific (tune `MIN_RERANK_SCORE` on your golden set, exactly as the harness is built to do).

Known residual misses (hashing D): three GST paraphrases (`electric cars…`, `freelancer verify ITC…`, `simplified two-rate…`) abstain because distinctive paraphrase tokens (`cars`, `freelancer`, `simplified`) don't appear in passages — the coverage gate trading recall for topical-trap precision. This is the documented frontier of the lexical stack, not a silent failure: every miss is an abstention, never a hallucination.

### 7.4 Growing the golden set

Append JSONL lines (schema above), run `make eval-ablations`, and check the gate. When you add documents to the corpus, add questions whose gold sections live in them — unanswerable questions must stay unanswerable *under the stated filters*.

## 8. Configuration reference

All tunables are `CLAUSEGUARD_*` env vars (see `.env.example`): LLM provider/model/keys, embedder (`hashing`|`fastembed`|`sentence-transformers`) + model, reranker (`lexical`|`fastembed`|`cross-encoder`) + model, Qdrant mode (`auto`|`server`|`memory`), gate thresholds (`MIN_RERANK_SCORE`, `MIN_COVERAGE`), cache TTL, upload size limit (`MAX_UPLOAD_MB`), log level. Defaults run fully offline.

## 9. Operations

- **Docker:** `docker compose up -d` → api + real Qdrant (+ `redis` profile). With `QDRANT_MODE=auto` (default) the app falls back to in-memory Qdrant when no server is reachable — identical behaviour, non-persistent.
- **Endpoints:** `GET /health`, `GET /metrics` (stage p50/p95, tokens, cache/abstention rates), `GET /documents` (with origin + chunk counts), `POST /documents/upload`, `GET /documents/uploads`, `DELETE /documents/{doc_id}`, `POST /ingest`, `POST /query`, `POST /query/stream`, `GET /` (UI), `GET /docs` (OpenAPI).
- **Reindexing:** restart with an empty store, or `POST /ingest {"force": true}`. Note: the on-disk manifest can outlive an in-memory store — the service force-ingests whenever the store is empty, so restarts are always consistent.
- **Tests:** `make test` (35 tests; unit suite needs no network/LLM; API tests boot the full app). Stress-tested separately: 40 concurrent queries (all 200, p95 ≈ 1.1 s), malformed/oversized/traversal/XSS-probe uploads (clean 4xx, no traversal, escaped rendering).

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "Docling unavailable" in logs | Optional extra not installed; PyMuPDF fallback is active. `pip install -e ".[parsing]"` for Docling structure/tables. |
| UI says "Could not reach the ClauseGuard API" | Server not running (`make serve`) or crashed — check `/health`. |
| Answer abstains unexpectedly | Check FY/status filters (superseded docs are hidden by default), then `MIN_COVERAGE`/`MIN_RERANK_SCORE` in `.env`; try "All years" to diagnose. |
| Upload rejected 400/413/415 | Respectively: unreadable/empty/not-a-PDF, >25 MB (raise `MAX_UPLOAD_MB`), wrong extension. |
| Uploaded doc not found by a query | Its FY/type/status tags must match the query filters exactly; use "All years"/"All documents" to verify it's indexed (check `/documents`). |
| Garbage PDF once returned 500 | Fixed: `%PDF` magic check + lock-tolerant cleanup (Windows file-locking). |
| First CI run slow | It ingests the official PDFs in-memory; expected. |
| Port 8000 busy | `uvicorn ... --port 8011` or stop the other process. |

## 11. Known limitations (honest list)

- **Stub LLM is extractive** — no arithmetic/multi-hop synthesis (e.g. computing tax from slabs); use a real provider for that. Retrieval/gating/verification are provider-agnostic.
- **Lexical stack abstains on some paraphrases** (see §7.3) — by design it errs toward silence; semantic adapters shift rather than remove the tradeoff.
- **Cross-encoder thresholds are model-specific** — calibrate `MIN_RERANK_SCORE` on your golden set per model.
- **PyMuPDF fallback parses tables as text lines** — Docling (optional) preserves table structure far better on complex layouts.
- **Golden set is small (46)** and derived from the curated extracts; treat ablation deltas as pipeline-relative evidence. Grow it against the official corpus before quoting absolute quality numbers.
- **Single-machine deployment** — in-memory store/cache by default; Docker Compose (Qdrant server + Redis) is the production shape. No auth on the API — do not expose it publicly as-is.

## 12. Glossary

- **Parent–child chunking** — index small chunks for retrieval precision, expand to their larger section context for generation.
- **BM25** — classic keyword ranking; exact-token leg of hybrid search.
- **RRF (Reciprocal Rank Fusion)** — merges ranked lists via `1/(k+rank)` without score calibration.
- **Coverage gate** — IDF-weighted fraction of query words present in retrieved evidence; catches topical-but-empty matches.
- **Abstention** — a structured refusal stating what's missing, instead of a guess.
- **Sidecar** — a `<file>.meta.json` next to a document carrying its temporal/type metadata.
- **FY** — financial year (India: April–March; written `2025-26`).
- **Golden dataset** — hand-labelled questions with known relevant passages, used for regression measurement.
