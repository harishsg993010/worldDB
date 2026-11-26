# vgw-mcp

MCP server exposing the `vgw-engine` memory as 9 tools. Two transports:

```
# stdio (default for Claude Code / desktop clients)
vgw-mcp --db worlds.db stdio

# streamable HTTP (MCP spec 2025-06-18)
vgw-mcp --db worlds.db http --port 8787 --host 127.0.0.1
```

## Build

```bash
cargo build --release -p vgw-mcp
# binary at target/release/vgw-mcp
```

## Tools

| Name | Description |
|---|---|
| `memory_write` | Save text or a conversation turn under one or more scopes. |
| `memory_recall` | Hybrid BM25+ANN semantic search within scope. |
| `memory_list` | Enumerate memories in a scope (pagination, retired toggle). |
| `memory_read` | Fetch a memory by id (full hex or ≥4-char prefix). |
| `memory_amend` | Replace a memory — writes a new node and a `supersedes` edge. |
| `memory_retire` | Close validity on one memory. |
| `memory_retire_all` | Close validity on every memory in a scope. |
| `memory_purge_scope` | Retire a scope and all its memories (needs `confirm="yes"`). |
| `memory_list_scopes` | Enumerate registered scopes, optionally filtered by `kind`. |

Scope parameters (flat — pass one or more):

- `user_id` — long-lived user identity
- `agent_id` — named agent
- `app_id` — application
- `run_id` — short-lived session / run

## Wiring into Claude Code

The project ships `.mcp.json` at the repo root — Claude Code picks it up
automatically in this workspace. It invokes the release binary against
`./worlds.db`. Override the path with the MCP client's env or edit the
`command` field.

## Smoke test

```bash
.venv/Scripts/python.exe mcp-server/tests/smoke.py
```

Exercises every tool end-to-end against an ephemeral DB and prints the
effects.

## Architecture

- Scopes are `Scope`-typed nodes with deterministic hashes (fixed
  `created_at = 0`) so the same `(kind, id)` tuple always resolves to
  the same node, even across processes.
- Memories are `Fact`-typed nodes. Each write attaches them to one
  `contains` edge per passed scope. Multi-scope memories have multiple
  incoming contains edges — retrieval is a union over those scopes.
- `memory_amend` preserves history via `supersedes` edges; the engine's
  handler closes the old memory's validity window atomically with the
  new node's write.
- `memory_retire` / `memory_retire_all` / `memory_purge_scope` use
  `Store::close_node_validity` — nodes stay content-addressed and
  recoverable via `include_retired=true`.

See `../benchmark.md` and `../examples/personal_agent/` for the broader
engine story.
