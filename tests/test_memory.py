import asyncio

from autogen_agent_memory_mini import AgentMemory
from autogen_core.memory import MemoryContent, MemoryMimeType
from autogen_core.model_context import BufferedChatCompletionContext
from autogen_core.models import UserMessage


def run(coro):
    return asyncio.run(coro)


def test_add_and_query(tmp_path):
    memory = AgentMemory(store=tmp_path / "memory.jsonl", session="test")
    run(
        memory.add(
            MemoryContent(
                content="The user prefers metric units",
                mime_type=MemoryMimeType.TEXT,
                metadata={"tags": ["preference"]},
            )
        )
    )
    run(
        memory.add(
            MemoryContent(
                content="Deploy window is Friday evening",
                mime_type=MemoryMimeType.TEXT,
            )
        )
    )
    result = run(memory.query("metric units preference"))
    assert result.results
    assert "metric" in result.results[0].content
    assert result.results[0].metadata["tags"] == ["autogen-memory", "preference"]


def test_session_isolation_and_empty_query(tmp_path):
    store = tmp_path / "memory.jsonl"
    first = AgentMemory(store=store, session="one")
    second = AgentMemory(store=store, session="two")
    run(
        first.add(
            MemoryContent(content="secret for one", mime_type=MemoryMimeType.TEXT)
        )
    )
    assert run(second.query("secret")).results == []
    assert len(run(first.query("")).results) == 1


def test_update_context(tmp_path):
    memory = AgentMemory(store=tmp_path / "memory.jsonl", session="ctx")
    run(
        memory.add(
            MemoryContent(
                content="Meal recipes must be vegan",
                mime_type=MemoryMimeType.TEXT,
            )
        )
    )
    context = BufferedChatCompletionContext(buffer_size=10)
    run(context.add_message(UserMessage(content="vegan meal ideas", source="user")))
    result = run(memory.update_context(context))
    assert result.memories.results
    messages = run(context.get_messages())
    assert any("vegan" in str(m.content).lower() for m in messages)


def test_clear_deletes_only_tagged_notes(tmp_path):
    from agent_memory import Memory as CoreMemory

    store = tmp_path / "memory.jsonl"
    memory = AgentMemory(store=store, session="keep")
    run(
        memory.add(
            MemoryContent(content="plugin note", mime_type=MemoryMimeType.TEXT)
        )
    )
    CoreMemory(store, session="keep").remember("cli note", session="keep")
    run(memory.clear())
    run(memory.close())
    assert memory.name == "agent-memory-mini"
    assert run(memory.query("plugin")).results == []
    assert len(run(memory.query("cli")).results) == 1
