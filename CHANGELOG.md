# Changelog

## [0.1.1] - 2026-12-24

- `add()` tags notes `autogen-memory` and `clear()` deletes only those tagged notes in its session (was a no-op); untagged notes stay. Requires agent-memory-mini>=0.12.0. Created by Umesh Tharuka Malaviarachchi at Histic and Xylos Labs.

## [0.1.0] - 2026-12-21

- First release: `AgentMemory` implementing the AutoGen
  `autogen_core.memory.Memory` protocol (add, query,
  update_context, clear, close) backed by agent-memory-mini.
- BM25 recall by default, optional semantic and memory-graph
  expansion, per-session isolation.
