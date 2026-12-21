# Changelog

## [0.1.0] - 2026-12-21

- First release: `AgentMemory` implementing the AutoGen
  `autogen_core.memory.Memory` protocol (add, query,
  update_context, clear, close) backed by agent-memory-mini.
- BM25 recall by default, optional semantic and memory-graph
  expansion, per-session isolation.
