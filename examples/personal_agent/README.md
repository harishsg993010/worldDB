# Personal knowledge-management agent

A minimal example app showing the engine's signature features end-to-end
on realistic personal memory data. No LLM required — everything runs
against the compiled `worlds` CLI.

## What it demonstrates

- **Worlds** — a `Projects` world containing the user's active projects,
  each of which is itself a world containing decisions/notes.
- **Supersession** — a project's "status" updates over time; only the
  latest status is surfaced by default, but history is recoverable.
- **Contradictions** — conflicting notes across sessions are preserved,
  not silently merged. Queries surface the conflict.
- **Timeline / `as_of`** — "what did my project state look like on
  March 15?" replays the historical snapshot.
- **Cross-world identity** — "Sarah" appears in multiple worlds and
  resolves to one entity via the Phase 4 resolver.

## Run it

```bash
# from the repo root
cargo build --release --bin worlds
python3 examples/personal_agent/run.py
```

The script walks through six scenarios and prints what it sees. Output
ends with a summary of which engine features fired.

## Files

- `run.py` — driver script (subprocess-based; no Python deps beyond
  stdlib).
- `data/journal.json` — synthetic journal entries used as the input
  memory.
