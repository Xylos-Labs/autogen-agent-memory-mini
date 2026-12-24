"""AutoGen Memory backed by agent-memory-mini."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_memory import Memory as AgentMemoryStore
from autogen_core import CancellationToken
from autogen_core.memory import (
    Memory,
    MemoryContent,
    MemoryMimeType,
    MemoryQueryResult,
    UpdateContextResult,
)
from autogen_core.model_context import ChatCompletionContext
from autogen_core.models import SystemMessage

_TAG = "autogen-memory"


class AgentMemory(Memory):
    """Local-first long-term memory for AutoGen agents.

    Notes live in an agent-memory-mini JSONL store, so they survive
    restarts and stay readable from the ``agent-memory`` CLI. No
    server, no API key, no embeddings required: recall uses BM25
    plus recency by default, with optional semantic (TF-IDF) and
    memory-graph expansion.

    ``clear()`` deletes only notes this plugin added (tagged
    ``autogen-memory``) in its session; other notes stay.
    """

    def __init__(
        self,
        store: str | Path | None = None,
        *,
        session: str = "default",
        name: str = "agent-memory-mini",
        limit: int = 5,
        semantic: bool = False,
        graph: bool = False,
    ) -> None:
        self._memory = AgentMemoryStore(
            Path(store) if store else None, session=session
        )
        self._session = session
        self._name = name
        self._limit = limit
        self._semantic = semantic
        self._graph = graph

    @property
    def name(self) -> str:
        return self._name

    async def add(
        self,
        content: MemoryContent,
        cancellation_token: CancellationToken | None = None,
    ) -> None:
        text = content.content
        if not isinstance(text, str) or not text.strip():
            return
        tags = [_TAG]
        if content.metadata and isinstance(content.metadata.get("tags"), list):
            tags += [str(t) for t in content.metadata["tags"] if str(t) != _TAG]
        self._memory.remember(text, tags=tags, session=self._session)

    async def query(
        self,
        query: str | MemoryContent = "",
        cancellation_token: CancellationToken | None = None,
        **kwargs: Any,
    ) -> MemoryQueryResult:
        text = query.content if isinstance(query, MemoryContent) else query
        limit = int(kwargs.get("limit", self._limit))
        if isinstance(text, str) and text.strip():
            notes = self._memory.recall(
                text,
                limit=limit,
                session=self._session,
                semantic=self._semantic,
                graph=self._graph,
            )
        else:
            notes = self._memory.list(limit=limit, session=self._session)
        return MemoryQueryResult(
            results=[
                MemoryContent(
                    content=note.get("text", ""),
                    mime_type=MemoryMimeType.TEXT,
                    metadata={
                        "id": note.get("id"),
                        "session": note.get("session"),
                        "tags": note.get("tags", []),
                    },
                )
                for note in notes
            ]
        )

    async def update_context(
        self, model_context: ChatCompletionContext
    ) -> UpdateContextResult:
        messages = await model_context.get_messages()
        query_text = ""
        for message in reversed(messages):
            content = getattr(message, "content", "")
            if isinstance(content, str) and content.strip():
                query_text = content
                break
        result = await self.query(query_text)
        if result.results:
            lines = [
                f"{i}. {item.content}"
                for i, item in enumerate(result.results, 1)
            ]
            await model_context.add_message(
                SystemMessage(
                    content="\nRelevant memory content:\n"
                    + "\n".join(lines)
                    + "\n"
                )
            )
        return UpdateContextResult(memories=result)

    async def clear(self) -> None:
        # Delete only this plugin's tagged notes in its session.
        # Untagged notes (for example CLI notes, or notes added by
        # plugin 0.1.0) stay untouched.
        for record in self._memory.list(session=self._session, tag=_TAG):
            self._memory.delete(record["id"])

    async def close(self) -> None:
        return None
