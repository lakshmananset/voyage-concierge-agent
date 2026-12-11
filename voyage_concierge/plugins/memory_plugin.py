"""ADK MemoryPersistencePlugin: ingests completed sessions into MemoryService."""

from __future__ import annotations

import logging

from google.adk.agents.invocation_context import InvocationContext
from google.adk.plugins.base_plugin import BasePlugin

logger = logging.getLogger("voyage_concierge.memory")


class MemoryPersistencePlugin(BasePlugin):
    """Automatically commits completed workflow runs to ADK MemoryService.

    Enables cross-session recall of traveler preferences, destinations, and
    past trip summaries via `recall_past_trips` or ADK's built-in `load_memory`.
    """

    def __init__(self, *, name: str = "voyage_memory_persistence_plugin") -> None:
        super().__init__(name=name)

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        memory_service = invocation_context.memory_service
        session = invocation_context.session
        if memory_service is None or session is None:
            return

        # Skip indexing while paused awaiting a HITL resume input
        if not session.events:
            return
        last_event = session.events[-1]
        if last_event.get_function_calls():
            return

        try:
            await memory_service.add_session_to_memory(session)
            logger.info(
                "Persisted session to long-term memory",
                extra={
                    "structured_fields": {
                        "event": "memory_persisted",
                        "session_id": session.id,
                        "user_id": session.user_id,
                    }
                },
            )
        except Exception as exc:
            logger.warning("Could not persist session to memory service: %s", exc)
