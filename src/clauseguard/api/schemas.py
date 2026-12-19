"""Strict request/response schemas (Pydantic v2)."""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    effective_fy: str | None = None  # e.g. "2025-26"; "all" disables the filter
    doc_type: str | None = None      # finance_act | circular | faq | notification
    status: str | None = "active"    # active | superseded | all
    use_cache: bool = True

    def filters(self) -> dict:
        return {"effective_fy": self.effective_fy, "doc_type": self.doc_type, "status": self.status}


class CitationOut(BaseModel):
    source_file: str
    section_ref: str
    page_number: int
    verified: bool


class ChunkOut(BaseModel):
    chunk_id: str
    doc_id: str = ""
    text: str
    source_file: str
    section_ref: str
    page_number: int
    effective_fy: str
    doc_type: str
    status: str
    chunk_type: str
    dense_score: float
    bm25_score: float
    rrf_score: float
    rerank_score: float


class QueryResponse(BaseModel):
    query: str
    answer: str
    abstained: bool
    confidence: float
    citations: list[CitationOut]
    chunks: list[ChunkOut]
    hallucinated_citations: int
    citation_accuracy: float
    cache_hit: bool
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    stage_latency_ms: dict
    filters: dict


class IngestRequest(BaseModel):
    force: bool = False


class HealthResponse(BaseModel):
    status: str
    documents_indexed: int
    provider: str
