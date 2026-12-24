# autogen-agent-memory-mini

Created by Umesh Tharuka Malaviarachchi at Xylos Labs.

AutoGen memory integration for
[agent-memory-mini](https://github.com/Xylos-Labs/agent-memory-mini):
local-first long-term memory for `AssistantAgent`, no server and no
API key. Notes live in a plain JSONL file, survive restarts, and
stay readable from the `agent-memory` CLI.

## Install

```bash
pip install autogen-agent-memory-mini
```

## Use

```python
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_core.memory import MemoryContent, MemoryMimeType
from autogen_agent_memory_mini import AgentMemory

memory = AgentMemory(session="user-1")

async def main():
    await memory.add(
        MemoryContent(
            content="The user prefers metric units",
            mime_type=MemoryMimeType.TEXT,
        )
    )
    agent = AssistantAgent(
        "assistant",
        model_client=model_client,  # your chat completion client
        memory=[memory],
    )
    ...

asyncio.run(main())
```

Recall uses BM25 plus recency by default. Pass `semantic=True` for
TF-IDF semantic recall or `graph=True` to expand results through
the memory graph. Pass `store=` to choose the JSONL file; otherwise
the agent-memory-mini CLI resolution rules apply.

`clear()` deletes only notes this plugin added (tagged `autogen-memory`);
use a new `session` for a fresh history.

## License

MIT licensed. Created by Umesh Tharuka Malaviarachchi at Xylos Labs.
