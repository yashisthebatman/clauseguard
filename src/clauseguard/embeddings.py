"""Embedding adapters.

- ``HashingEmbedder``: deterministic feature-hashing + word/char n-grams.
  Runs offline with zero downloads; good enough for lexical-semantic overlap
  and fully reproducible in tests/CI.
- ``SentenceTransformerEmbedder``: local/open-weights models (e.g. bge-m3).
"""

import hashlib
import math
import re
from typing import Protocol

_TOKEN = re.compile(r"[a-z0-9][a-z0-9()./-]*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


STOPWORDS = {
    "a", "an", "the", "of", "on", "in", "for", "to", "by", "under", "with",
    "and", "or", "is", "are", "was", "were", "be", "been", "what", "which",
    "how", "much", "many", "does", "do", "did", "can", "when", "from", "into",
    "per", "as", "at", "it", "this", "that",
    # domain-generic words present in nearly every tax passage: counting
    # them lets unrelated "income tax" questions clear confidence gates
    "income", "tax", "taxes",
}


def content_tokens(text: str) -> set[str]:
    """Tokens minus stopwords — the words that actually discriminate."""
    return {t for t in tokenize(text) if t not in STOPWORDS}


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Bag of word n-grams + char n-grams hashed into a normalised vector."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        toks = tokenize(text)
        feats: list[str] = list(toks)
        feats += [f"{toks[i]} {toks[i+1]}" for i in range(len(toks) - 1)]
        for t in toks:
            if len(t) > 4:
                feats += [t[i:i+4] for i in range(len(t) - 3)]
        return feats

    @staticmethod
    def _hash(feat: str, dim: int) -> int:
        return int.from_bytes(hashlib.md5(feat.encode()).digest()[:4], "little") % dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for f in self._features(text):
                vec[self._hash(f, self.dim)] += 1.0
            # sub-linear scaling dampens very frequent terms
            vec = [math.log1p(v) if v else 0.0 for v in vec]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "BAAI/bge-m3", dim: int = 1024):
        from sentence_transformers import SentenceTransformer  # lazy

        self._model = SentenceTransformer(model)
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, v)) for v in vecs]


class FastEmbedEmbedder:
    """ONNX embeddings via fastembed (no torch; models download once from HF)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding  # lazy

        self._model = TextEmbedding(model_name=model)
        probe = list(self._model.embed(["dimension probe"]))
        self.dim = len(probe[0]) if probe else 384

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [list(map(float, v)) for v in self._model.embed(texts)]


def build_embedder(kind: str, model: str, dim: int) -> Embedder:
    if kind == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder(model)
        except Exception:  # pragma: no cover - missing optional dep  # noqa: BLE001
            return HashingEmbedder(dim)
    if kind == "fastembed":
        try:
            return FastEmbedEmbedder(model)
        except Exception:  # pragma: no cover - missing dep/model download failed  # noqa: BLE001
            return HashingEmbedder(dim)
    return HashingEmbedder(dim)


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
