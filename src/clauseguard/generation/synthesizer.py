"""LLM synthesis layer: provider-agnostic adapters with retries, timeouts
and token accounting, plus a grounded offline ``StubProvider``.

The stub is extractive by design: it only ever emits sentences taken
verbatim from retrieved chunks, each with a citation — so in offline mode
the system provably cannot hallucinate facts beyond its sources.
"""

import re
import time
from dataclasses import dataclass
from typing import Iterator, Protocol

import httpx

from clauseguard.embeddings import tokenize
from clauseguard.generation.prompts import build_messages
from clauseguard.retrieval.hybrid import RetrievedChunk
from clauseguard.telemetry.tracing import get_logger, get_tracer, metrics

log = get_logger("clauseguard.synthesizer")
tracer = get_tracer("clauseguard.synthesizer")

ABSTAIN_PREFIX = "I cannot answer from the provided sources:"


@dataclass
class GenerationResult:
    answer: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    abstained: bool = False


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(self, messages: list[dict[str, str]]) -> tuple[str, int, int]: ...

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]: ...


def _cite(rc: RetrievedChunk) -> str:
    c = rc.chunk
    return f"[{c.source_file} | {c.section_ref} | p.{c.page_number}]"


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [p.strip() for p in parts if p.strip()]


def _relevant_lines(query: str, text: str) -> list[str]:
    """Pick the lines/sentences of a chunk that actually bear on the query.

    Requires >=2 discriminating (non-stopword) token overlaps per line so
    incidental single-word matches cannot fabricate an answer.
    """
    from clauseguard.embeddings import content_tokens

    qtoks = content_tokens(query) or set(tokenize(query))
    min_overlap = 2 if len(qtoks) > 2 else 1
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    scored: list[tuple[int, str]] = []
    for line in lines:
        if line.startswith("|---"):
            continue
        overlap = len(qtoks & content_tokens(line))
        if overlap >= min_overlap:
            scored.append((overlap, line))
    if not scored:
        return []
    # tables: keep header + best rows; prose: keep best sentences
    if lines and lines[0].startswith("|"):
        header = lines[0]
        sep = lines[1] if len(lines) > 1 and lines[1].startswith("|---") else None
        rows = sorted(scored, key=lambda x: -x[0])
        body = [r for _, r in rows if r != header][:4]
        return [header] + ([sep] if sep else []) + body
    return [s for _, s in sorted(scored, key=lambda x: -x[0])[:2]]


class StubProvider:
    """Offline extractive synthesizer (see module docstring)."""

    name = "stub"
    model = "extractive-grounded-v1"

    def complete(self, messages: list[dict[str, str]]) -> tuple[str, int, int]:
        user = messages[-1]["content"]
        query = ""
        m = re.search(r"Question:\s*(.*?)\n\nAnswer", user, re.DOTALL)
        if m:
            query = m.group(1).strip()
        contexts = re.findall(r'<context id="\d+"[^>]*>(.*?)</context>', user, re.DOTALL)
        metas = re.findall(r'<context id="\d+" source="([^"]*)" section="([^"]*)" page="(\d+)"', user)
        blocks: list[str] = []
        for (source, section, page), ctx in zip(metas, contexts):
            chosen = _relevant_lines(query, ctx)
            if not chosen:
                continue
            cite = f"[{source} | {section} | p.{page}]"
            if chosen[0].startswith("|"):
                blocks.append("\n".join(chosen) + f"\n{cite}")
            else:
                blocks.append(" ".join(chosen) + f" {cite}")
        if not blocks:
            answer = (f"{ABSTAIN_PREFIX} no retrieved passage addresses this question. "
                      "Missing: a source passage covering the asked provision, rate or threshold "
                      "for the requested financial year.")
        else:
            answer = "\n\n".join(blocks)
        return answer, len(user.split()), len(answer.split())

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        answer, _, _ = self.complete(messages)
        for piece in re.split(r"(?<=[.!?])\s+|\n\n", answer):
            piece = piece.strip()
            if piece:
                yield piece + "\n\n"


class HttpProviderBase:
    name = "http"

    def __init__(self, model: str, timeout: float = 60.0, max_retries: int = 3):
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def _post_with_retry(self, url: str, payload: dict, headers: dict) -> dict:
        backoff = 0.5
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, json=payload, headers=headers)
                    resp.raise_for_status()
                    return resp.json()
            except Exception as exc:
                last_exc = exc
                log.warning("LLM call failed (attempt %s): %s", attempt + 1, exc)
                time.sleep(backoff)
                backoff *= 2
        raise RuntimeError(f"LLM provider {self.name} failed after retries: {last_exc}")

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        # Non-streaming providers: yield the completed answer once. SSE
        # framing/timing is handled by the API layer either way.
        answer, _, _ = self.complete(messages)
        yield answer


class OpenAIProvider(HttpProviderBase):
    name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", **kw):
        super().__init__(model, **kw)
        self.api_key = api_key

    def complete(self, messages):
        data = self._post_with_retry(
            "https://api.openai.com/v1/chat/completions",
            {"model": self.model, "messages": messages, "temperature": 0},
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        usage = data.get("usage", {})
        return (data["choices"][0]["message"]["content"], usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0))


class GeminiProvider(HttpProviderBase):
    name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash", **kw):
        super().__init__(model, **kw)
        self.api_key = api_key

    def complete(self, messages):
        contents, system = [], ""
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                contents.append({"role": "user", "parts": [{"text": m["content"]}]})
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}"
               f":generateContent?key={self.api_key}")
        data = self._post_with_retry(url, {"systemInstruction": {"parts": [{"text": system}]},
                                           "contents": contents}, {"Content-Type": "application/json"})
        usage = data.get("usageMetadata", {})
        return (data["candidates"][0]["content"]["parts"][0]["text"],
                usage.get("promptTokenCount", 0), usage.get("completionTokenCount", 0))


class OllamaProvider(HttpProviderBase):
    name = "ollama"

    def __init__(self, base_url: str, model: str = "llama3.1", **kw):
        super().__init__(model, **kw)
        self.base_url = base_url.rstrip("/")

    def complete(self, messages):
        data = self._post_with_retry(f"{self.base_url}/api/chat",
                                     {"model": self.model, "messages": messages, "stream": False}, {})
        return data["message"]["content"], data.get("prompt_eval_count", 0), data.get("eval_count", 0)


def build_provider(settings) -> LLMProvider:
    kw = {"timeout": settings.llm_timeout_seconds, "max_retries": settings.llm_max_retries}
    kind = settings.llm_provider.lower()
    if kind == "openai" and settings.openai_api_key:
        return OpenAIProvider(settings.openai_api_key, settings.llm_model, **kw)
    if kind == "gemini" and settings.gemini_api_key:
        return GeminiProvider(settings.gemini_api_key, settings.llm_model, **kw)
    if kind == "ollama":
        return OllamaProvider(settings.ollama_base_url, settings.llm_model, **kw)
    return StubProvider()


def is_abstention(answer: str) -> bool:
    low = answer.lower()
    return ABSTAIN_PREFIX.lower() in low or "cannot answer from the provided" in low


class Synthesizer:
    def __init__(self, provider: LLMProvider):
        self.provider = provider

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        with tracer.start_as_current_span("generation.llm") as span:
            started = time.perf_counter()
            messages = build_messages(query, chunks)
            text, ptok, ctok = self.provider.complete(messages)
            latency = (time.perf_counter() - started) * 1000
            metrics.add_tokens(self.provider.name, ptok, ctok)
            span.set_attribute("provider", self.provider.name)
            span.set_attribute("latency_ms", round(latency, 1))
            return GenerationResult(answer=text.strip(), provider=self.provider.name,
                                    model=self.provider.model, prompt_tokens=ptok,
                                    completion_tokens=ctok, latency_ms=round(latency, 2),
                                    abstained=is_abstention(text))

    def stream(self, query: str, chunks: list[RetrievedChunk]) -> Iterator[tuple[str, GenerationResult]]:
        """Yield (token_text, partial_result) pieces; final piece carries counts."""
        messages = build_messages(query, chunks)
        started = time.perf_counter()
        parts: list[str] = []
        for piece in self.provider.stream(messages):
            parts.append(piece)
            yield piece, GenerationResult(answer="".join(parts), provider=self.provider.name,
                                          model=self.provider.model, prompt_tokens=0,
                                          completion_tokens=0, latency_ms=0.0,
                                          abstained=is_abstention("".join(parts)))
        text = "".join(parts)
        metrics.add_tokens(self.provider.name, len(str(messages).split()), len(text.split()))
        yield "", GenerationResult(answer=text.strip(), provider=self.provider.name,
                                   model=self.provider.model,
                                   prompt_tokens=len(str(messages).split()),
                                   completion_tokens=len(text.split()),
                                   latency_ms=round((time.perf_counter() - started) * 1000, 2),
                                   abstained=is_abstention(text))
