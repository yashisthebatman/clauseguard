"""Versioned grounding prompts. Bump PROMPT_VERSION on any change; the
version is stamped into every answer's telemetry for reproducibility."""

from clauseguard.retrieval.hybrid import RetrievedChunk

PROMPT_VERSION = "clauseguard-grounded-v3"

SYSTEM_PROMPT = """You are ClauseGuard, a compliance assistant for Indian Income Tax and GST law.

Rules — these are absolute:
1. Answer ONLY from the <context> blocks below. Never use outside knowledge about tax law.
2. Cite every factual claim inline in exactly this format: [source_file | section_ref | p.<page>]
   e.g. [finance-act-2025.md | Section 115BAC — New Regime Slabs | p.3]
3. If the context does not answer the question, or evidence conflicts across
   amendments/years, say so explicitly: "I cannot answer from the provided
   sources:" followed by what is missing. Never guess a rate, threshold or date.
4. Respect the financial-year scope in the context. Do not mix rules from
   different FYs in one answer without flagging the difference.
5. Keep the answer short, structured, and specific. Quote rates and thresholds exactly as written."""


def build_messages(query: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
    blocks: list[str] = []
    for i, rc in enumerate(chunks):
        c = rc.chunk
        text = rc.expanded_text or c.text
        blocks.append(
            f'<context id="{i+1}" source="{c.source_file}" section="{c.section_ref}" '
            f'page="{c.page_number}" fy="{c.effective_fy}" status="{c.status}">\n{text}\n</context>')
    context = "\n\n".join(blocks) if blocks else "<context>No sources retrieved.</context>"
    user = f"{context}\n\nQuestion: {query}\n\nAnswer with inline citations, or abstain explicitly."
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
