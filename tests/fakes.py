"""Deterministic FakeLlm helper for offline ADK unit, integration, and eval tests."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import PrivateAttr


class ScriptedTurn:
    """Single scripted model response: either text/JSON or a tool function call."""

    def __init__(
        self,
        *,
        text: str | None = None,
        json_payload: dict[str, Any] | None = None,
        tool_call: tuple[str, dict[str, Any]] | None = None,
        prompt_tokens: int = 120,
        completion_tokens: int = 80,
    ) -> None:
        self.text = text
        self.json_payload = json_payload
        self.tool_call = tool_call
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class FakeLlm(BaseLlm):
    """Deterministic BaseLlm implementation for reproducible offline tests."""

    _turns: list[ScriptedTurn] = PrivateAttr(default_factory=list)
    _requests: list[LlmRequest] = PrivateAttr(default_factory=list)

    def __init__(
        self,
        turns: list[ScriptedTurn | str | dict[str, Any]],
        *,
        model: str = "fake-gemini-2.5-flash",
    ) -> None:
        super().__init__(model=model)
        normalized: list[ScriptedTurn] = []
        for item in turns:
            if isinstance(item, ScriptedTurn):
                normalized.append(item)
            elif isinstance(item, dict):
                normalized.append(ScriptedTurn(json_payload=item))
            else:
                normalized.append(ScriptedTurn(text=str(item)))
        self._turns = normalized
        self._requests = []

    @property
    def recorded_requests(self) -> list[LlmRequest]:
        return list(self._requests)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self._requests.append(llm_request)
        if not self._turns:
            turn = ScriptedTurn(text="ok")
        else:
            turn = self._turns.pop(0) if len(self._turns) > 1 else self._turns[0]

        parts: list[types.Part] = []
        if turn.tool_call is not None:
            fn_name, fn_args = turn.tool_call
            parts.append(
                types.Part(
                    function_call=types.FunctionCall(
                        id=f"call_{len(self._requests)}_{fn_name}",
                        name=fn_name,
                        args=fn_args,
                    )
                )
            )
        elif turn.json_payload is not None:
            parts.append(types.Part(text=json.dumps(turn.json_payload)))
        else:
            parts.append(types.Part(text=turn.text or ""))

        usage = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=turn.prompt_tokens,
            candidates_token_count=turn.completion_tokens,
            total_token_count=turn.prompt_tokens + turn.completion_tokens,
        )
        yield LlmResponse(
            content=types.Content(role="model", parts=parts),
            usage_metadata=usage,
        )
