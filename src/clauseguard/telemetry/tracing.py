"""Structured logging, OpenTelemetry spans, and a lightweight metrics registry."""

import json
import logging
import statistics
import sys
import threading
import time
from collections import defaultdict

from opentelemetry import trace


def get_logger(name: str = "clauseguard") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)

        class _Json(logging.Formatter):
            def format(self, record: logging.LogRecord) -> str:
                payload = {
                    "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
                    "level": record.levelname,
                    "logger": record.name,
                    "msg": record.getMessage(),
                }
                extra = getattr(record, "extra_fields", None)
                if extra:
                    payload.update(extra)
                return json.dumps(payload, default=str)

        handler.setFormatter(_Json())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def get_tracer(name: str = "clauseguard"):
    return trace.get_tracer(name)


class MetricsRegistry:
    """Thread-safe in-process metrics exposed at /metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latencies_ms: list[float] = []
        self._stage_latencies: dict[str, list[float]] = defaultdict(list)
        self._counters: dict[str, int] = defaultdict(int)
        self._tokens: dict[str, int] = defaultdict(int)
        self._started = time.time()

    def record_latency(self, ms: float, stage: str | None = None) -> None:
        with self._lock:
            self._latencies_ms.append(ms)
            if stage:
                self._stage_latencies[stage].append(ms)

    def incr(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counters[name] += n

    def add_tokens(self, provider: str, prompt: int, completion: int) -> None:
        with self._lock:
            self._tokens[f"{provider}_prompt"] += prompt
            self._tokens[f"{provider}_completion"] += completion

    @staticmethod
    def _pct(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        vals = sorted(values)
        idx = min(len(vals) - 1, int(round((p / 100) * (len(vals) - 1))))
        return round(vals[idx], 2)

    def snapshot(self) -> dict:
        with self._lock:
            lat = list(self._latencies_ms)
            stages = {k: {"count": len(v), "p50_ms": self._pct(v, 50), "p95_ms": self._pct(v, 95)}
                      for k, v in self._stage_latencies.items()}
            total_q = self._counters.get("queries_total", 0)
            return {
                "uptime_seconds": round(time.time() - self._started, 1),
                "latency_ms": {"count": len(lat), "p50": self._pct(lat, 50),
                               "p95": self._pct(lat, 95), "p99": self._pct(lat, 99),
                               "mean": round(statistics.mean(lat), 2) if lat else 0.0},
                "stages": stages,
                "counters": dict(self._counters),
                "tokens": dict(self._tokens),
                "cache_hit_rate": round(self._counters.get("cache_hits", 0) / total_q, 4) if total_q else 0.0,
                "abstention_rate": round(self._counters.get("abstentions", 0) / total_q, 4) if total_q else 0.0,
            }


metrics = MetricsRegistry()
