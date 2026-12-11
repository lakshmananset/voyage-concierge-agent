"""ADK ObservabilityPlugin: OpenTelemetry spans, token accounting, and JSON logs."""

from __future__ import annotations

import logging
import time
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from google.genai import types
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from voyage_concierge.observability.telemetry import (
    METRICS,
    MetricsRegistry,
    configure_observability,
)

logger = logging.getLogger("voyage_concierge.observability")


class ObservabilityPlugin(BasePlugin):
    """App-wide ADK plugin capturing OpenTelemetry spans, latency, and token metrics."""

    def __init__(
        self,
        *,
        name: str = "voyage_observability_plugin",
        metrics: MetricsRegistry | None = None,
        tracer: trace.Tracer | None = None,
    ) -> None:
        super().__init__(name=name)
        self._metrics = metrics or METRICS
        self._tracer = tracer or configure_observability()
        self._run_spans: dict[str, trace.Span] = {}
        self._tool_starts: dict[str, tuple[float, trace.Span]] = {}

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
        inv_id = invocation_context.invocation_id
        session_id = invocation_context.session.id if invocation_context.session else "unknown"
        user_id = invocation_context.session.user_id if invocation_context.session else "unknown"
        span = self._tracer.start_span(
            "voyage.workflow.run",
            attributes={
                "adk.invocation.id": inv_id,
                "adk.session.id": session_id,
                "adk.user.id": user_id,
                "adk.app.name": invocation_context.app_name,
            },
        )
        self._run_spans[inv_id] = span
        logger.info(
            "Workflow run started",
            extra={
                "structured_fields": {
                    "event": "run_start",
                    "invocation_id": inv_id,
                    "session_id": session_id,
                    "user_id": user_id,
                }
            },
        )
        return None

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        inv_id = invocation_context.invocation_id
        self._metrics.record_agent_run(failed=False)
        span = self._run_spans.pop(inv_id, None)
        if span is not None:
            span.set_status(Status(StatusCode.OK))
            span.end()
        logger.info(
            "Workflow run finished",
            extra={
                "structured_fields": {
                    "event": "run_end",
                    "invocation_id": inv_id,
                }
            },
        )

    async def on_run_error_callback(
        self, *, invocation_context: InvocationContext, error: Exception
    ) -> None:
        inv_id = invocation_context.invocation_id
        self._metrics.record_agent_run(failed=True)
        span = self._run_spans.pop(inv_id, None)
        if span is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
            span.end()
        logger.error(
            "Workflow run failed",
            extra={
                "structured_fields": {
                    "event": "run_error",
                    "invocation_id": inv_id,
                    "error_type": type(error).__name__,
                }
            },
        )

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        logger.info(
            "Agent node entered",
            extra={
                "structured_fields": {
                    "event": "agent_start",
                    "agent_name": agent.name,
                    "invocation_id": callback_context.invocation_id,
                }
            },
        )
        return None

    async def after_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        logger.info(
            "Agent node completed",
            extra={
                "structured_fields": {
                    "event": "agent_end",
                    "agent_name": agent.name,
                    "invocation_id": callback_context.invocation_id,
                }
            },
        )
        return None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        model_name = getattr(llm_request, "model", "unknown") or "unknown"
        logger.debug(
            "LLM request dispatched",
            extra={
                "structured_fields": {
                    "event": "model_start",
                    "agent_name": callback_context.agent_name,
                    "model": model_name,
                    "invocation_id": callback_context.invocation_id,
                }
            },
        )
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        usage = getattr(llm_response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        self._metrics.record_llm_usage(prompt_tokens, completion_tokens)

        with self._tracer.start_as_current_span(
            "voyage.llm.response",
            attributes={
                "gen_ai.system": "google_adk",
                "adk.agent.name": callback_context.agent_name,
                "gen_ai.usage.input_tokens": prompt_tokens,
                "gen_ai.usage.output_tokens": completion_tokens,
            },
        ):
            logger.info(
                "LLM response recorded",
                extra={
                    "structured_fields": {
                        "event": "model_end",
                        "agent_name": callback_context.agent_name,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    }
                },
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        key = f"{tool_context.invocation_id}:{tool.name}:{id(tool_args)}"
        span = self._tracer.start_span(
            f"voyage.tool.{tool.name}",
            attributes={
                "gen_ai.tool.name": tool.name,
                "adk.invocation.id": tool_context.invocation_id,
                "adk.tool.arg_keys": ",".join(sorted(tool_args.keys())),
            },
        )
        self._tool_starts[key] = (time.perf_counter(), span)
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        key = f"{tool_context.invocation_id}:{tool.name}:{id(tool_args)}"
        started = self._tool_starts.pop(key, None)
        elapsed_ms = (time.perf_counter() - started[0]) * 1000.0 if started else 0.0
        errored = isinstance(result, dict) and result.get("status") == "error"
        self._metrics.record_tool_call(tool.name, elapsed_ms, errored=errored)

        if started is not None:
            span = started[1]
            span.set_attribute("voyage.tool.latency_ms", round(elapsed_ms, 2))
            span.set_attribute("voyage.tool.errored", errored)
            span.set_status(Status(StatusCode.ERROR if errored else StatusCode.OK))
            span.end()

        logger.info(
            "Tool call completed",
            extra={
                "structured_fields": {
                    "event": "tool_end",
                    "tool_name": tool.name,
                    "latency_ms": round(elapsed_ms, 2),
                    "errored": errored,
                }
            },
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        key = f"{tool_context.invocation_id}:{tool.name}:{id(tool_args)}"
        started = self._tool_starts.pop(key, None)
        elapsed_ms = (time.perf_counter() - started[0]) * 1000.0 if started else 0.0
        self._metrics.record_tool_call(tool.name, elapsed_ms, errored=True)
        if started is not None:
            span = started[1]
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
            span.end()
        logger.error(
            "Tool execution raised exception",
            extra={
                "structured_fields": {
                    "event": "tool_error",
                    "tool_name": tool.name,
                    "error_type": type(error).__name__,
                }
            },
        )
        return None
