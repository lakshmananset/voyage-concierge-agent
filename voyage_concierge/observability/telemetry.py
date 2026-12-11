"""OpenTelemetry tracing, structured JSON logging, PII redaction, and metrics registry."""

from __future__ import annotations

import json
import logging
import re
import threading
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

from voyage_concierge.config import Settings, get_settings

# Regex patterns for scrubbing accidental PII or secrets from logs/traces
_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z]{16,})\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-+/=]{12,}"), "Bearer [REDACTED_TOKEN]"),
]

# Approximate per-1M token USD pricing for synthetic cost telemetry (Gemini 2.5 Flash tier)
_INPUT_USD_PER_1M = 0.15
_OUTPUT_USD_PER_1M = 0.60


def redact_sensitive_text(text: str) -> str:
    """Scrub payment card numbers, SSNs, emails, and API tokens from free text."""
    scrubbed = text
    for pattern, replacement in _PII_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


class JsonLogFormatter(logging.Formatter):
    """Structured JSON formatter with active OpenTelemetry trace/span correlation."""

    def format(self, record: logging.LogRecord) -> str:
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span else None
        trace_id = format(span_ctx.trace_id, "032x") if span_ctx and span_ctx.is_valid else ""
        span_id = format(span_ctx.span_id, "016x") if span_ctx and span_ctx.is_valid else ""

        payload: dict[str, Any] = {
            "timestamp": datetime.now(tz=UTC).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": redact_sensitive_text(record.getMessage()),
            "trace_id": trace_id,
            "span_id": span_id,
        }
        extra_fields = getattr(record, "structured_fields", None)
        if isinstance(extra_fields, dict):
            for k, v in extra_fields.items():
                payload[k] = redact_sensitive_text(v) if isinstance(v, str) else v

        if record.exc_info:
            payload["exception"] = redact_sensitive_text(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


class MetricsRegistry:
    """Thread-safe in-process operational metrics store exposed on `/metrics`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.agent_runs_total: int = 0
            self.agent_errors_total: int = 0
            self.llm_calls_total: int = 0
            self.llm_prompt_tokens_total: int = 0
            self.llm_completion_tokens_total: int = 0
            self.llm_estimated_cost_usd: float = 0.0
            self.tool_calls_by_name: dict[str, int] = defaultdict(int)
            self.tool_errors_by_name: dict[str, int] = defaultdict(int)
            self.tool_latencies_ms: dict[str, list[float]] = defaultdict(list)
            self.guardrail_blocks_total: int = 0
            self.refinement_loops_total: int = 0
            self.verification_passed_total: int = 0
            self.verification_failed_total: int = 0
            self.hitl_approved_total: int = 0
            self.hitl_declined_total: int = 0

    def record_agent_run(self, *, failed: bool = False) -> None:
        with self._lock:
            self.agent_runs_total += 1
            if failed:
                self.agent_errors_total += 1

    def record_llm_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            self.llm_calls_total += 1
            self.llm_prompt_tokens_total += max(0, prompt_tokens)
            self.llm_completion_tokens_total += max(0, completion_tokens)
            self.llm_estimated_cost_usd += (
                max(0, prompt_tokens) / 1_000_000.0
            ) * _INPUT_USD_PER_1M + (max(0, completion_tokens) / 1_000_000.0) * _OUTPUT_USD_PER_1M

    def record_tool_call(self, tool_name: str, latency_ms: float, *, errored: bool = False) -> None:
        with self._lock:
            self.tool_calls_by_name[tool_name] += 1
            self.tool_latencies_ms[tool_name].append(round(latency_ms, 3))
            if errored:
                self.tool_errors_by_name[tool_name] += 1

    def record_guardrail_block(self) -> None:
        with self._lock:
            self.guardrail_blocks_total += 1

    def record_verification(self, *, approved: bool, is_retry: bool = False) -> None:
        with self._lock:
            if is_retry:
                self.refinement_loops_total += 1
            if approved:
                self.verification_passed_total += 1
            else:
                self.verification_failed_total += 1

    def record_hitl_decision(self, *, approved: bool) -> None:
        with self._lock:
            if approved:
                self.hitl_approved_total += 1
            else:
                self.hitl_declined_total += 1

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable operational metrics summary."""
        with self._lock:
            latency_summary: dict[str, dict[str, float]] = {}
            for name, samples in self.tool_latencies_ms.items():
                ordered = sorted(samples)
                p95_idx = min(len(ordered) - 1, int(0.95 * len(ordered)))
                latency_summary[name] = {
                    "count": float(len(ordered)),
                    "avg_ms": round(sum(ordered) / len(ordered), 2),
                    "p95_ms": round(ordered[p95_idx], 2),
                }
            return {
                "agent_runs_total": self.agent_runs_total,
                "agent_errors_total": self.agent_errors_total,
                "llm_calls_total": self.llm_calls_total,
                "llm_prompt_tokens_total": self.llm_prompt_tokens_total,
                "llm_completion_tokens_total": self.llm_completion_tokens_total,
                "llm_estimated_cost_usd": round(self.llm_estimated_cost_usd, 6),
                "tool_calls_by_name": dict(self.tool_calls_by_name),
                "tool_errors_by_name": dict(self.tool_errors_by_name),
                "tool_latency_ms": latency_summary,
                "guardrail_blocks_total": self.guardrail_blocks_total,
                "refinement_loops_total": self.refinement_loops_total,
                "verification_passed_total": self.verification_passed_total,
                "verification_failed_total": self.verification_failed_total,
                "hitl_approved_total": self.hitl_approved_total,
                "hitl_declined_total": self.hitl_declined_total,
            }

    def to_prometheus_text(self) -> str:
        """Render key counters in Prometheus exposition format."""
        snap = self.snapshot()
        lines = [
            "# HELP voyage_agent_runs_total Total workflow invocations.",
            "# TYPE voyage_agent_runs_total counter",
            f"voyage_agent_runs_total {snap['agent_runs_total']}",
            "# HELP voyage_llm_tokens_total Total LLM tokens consumed.",
            "# TYPE voyage_llm_tokens_total counter",
            f'voyage_llm_tokens_total{{type="prompt"}} {snap["llm_prompt_tokens_total"]}',
            f'voyage_llm_tokens_total{{type="completion"}} {snap["llm_completion_tokens_total"]}',
            "# HELP voyage_llm_estimated_cost_usd Estimated cumulative LLM spend in USD.",
            "# TYPE voyage_llm_estimated_cost_usd counter",
            f"voyage_llm_estimated_cost_usd {snap['llm_estimated_cost_usd']}",
            "# HELP voyage_guardrail_blocks_total Total guardrail interventions.",
            "# TYPE voyage_guardrail_blocks_total counter",
            f"voyage_guardrail_blocks_total {snap['guardrail_blocks_total']}",
            "# HELP voyage_refinement_loops_total Total itinerary refinement iterations triggered.",
            "# TYPE voyage_refinement_loops_total counter",
            f"voyage_refinement_loops_total {snap['refinement_loops_total']}",
            "# HELP voyage_verification_total Verification verdicts.",
            "# TYPE voyage_verification_total counter",
            f'voyage_verification_total{{result="approved"}} {snap["verification_passed_total"]}',
            f'voyage_verification_total{{result="failed"}} {snap["verification_failed_total"]}',
        ]
        for tool_name, count in sorted(snap["tool_calls_by_name"].items()):
            lines.append(f'voyage_tool_calls_total{{tool="{tool_name}"}} {count}')
        return "\n".join(lines) + "\n"


METRICS = MetricsRegistry()
_TELEMETRY_CONFIGURED = False


def configure_observability(settings: Settings | None = None) -> trace.Tracer:
    """Configure OpenTelemetry TracerProvider and structured JSON logging once."""
    global _TELEMETRY_CONFIGURED
    cfg = settings or get_settings()

    root_logger = logging.getLogger("voyage_concierge")
    root_logger.setLevel(getattr(logging, cfg.log_level.upper(), logging.INFO))
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        if cfg.log_json:
            handler.setFormatter(JsonLogFormatter())
        else:
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
            )
        root_logger.addHandler(handler)
        root_logger.propagate = False

    if cfg.otel_enabled and not _TELEMETRY_CONFIGURED:
        resource = Resource.create(
            {
                "service.name": cfg.otel_service_name,
                "service.version": cfg.app_version,
            }
        )
        provider = TracerProvider(resource=resource)

        if cfg.otel_exporter_otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=cfg.otel_exporter_otlp_endpoint))
            )
        if cfg.otel_console_export:
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

        trace.set_tracer_provider(provider)
        _TELEMETRY_CONFIGURED = True

    return trace.get_tracer(cfg.otel_service_name, cfg.app_version)
