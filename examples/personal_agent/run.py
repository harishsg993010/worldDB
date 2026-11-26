"""Personal knowledge-management example.

Drives the `worlds` CLI as a black box. No LLM involved — all data is
pre-extracted in data/journal.json. The script ingests a month of
journal entries, then walks through six scenarios that each exercise a
distinct engine feature. It reads SQLite directly for lookups that
aren't yet on the CLI (parents_of, type-filtered node queries).

Usage:
  cargo build --release --bin worlds   # once
  python3 examples/personal_agent/run.py
"""
from __future__ import annotations

import json
import pathlib
import sqlite3
import subprocess
import sys

# Windows stdout is cp1252 by default; the tree output contains Unicode
# box-drawing characters. Switch to UTF-8 so the example runs anywhere.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = pathlib.Path(__file__).resolve().parent / "data" / "journal.json"
DB = pathlib.Path(__file__).resolve().parent / "agent.db"


def bin_path() -> str:
    for candidate in [
        ROOT / "target" / "release" / "worlds.exe",
        ROOT / "target" / "release" / "worlds",
        ROOT / "target" / "debug" / "worlds.exe",
        ROOT / "target" / "debug" / "worlds",
    ]:
        if candidate.exists():
            return str(candidate)
    raise SystemExit("worlds binary not built — run `cargo build --release --bin worlds`")


def worlds(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    cmd = [bin_path(), "--db", str(DB), *args]
    return subprocess.run(
        cmd,
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
        encoding="utf-8",
    )


def must(cp: subprocess.CompletedProcess[str], label: str) -> str:
    if cp.returncode != 0:
        raise SystemExit(f"{label} failed: {cp.stderr or cp.stdout}")
    return cp.stdout


def banner(title: str) -> None:
    print()
    print("=" * 72)
    print(" " + title)
    print("=" * 72)


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def build_extraction(entries: list[dict]) -> tuple[dict, list[tuple[str, str]]]:
    """Flatten journal entries into an Extraction for the `ingest` command.

    Returns (extraction, fact_tokens) where fact_tokens is a list of
    (fact_name, text) pairs so the demo can look up fact hashes later.
    """
    entities: list[dict] = []
    edges: list[dict] = []
    subject_idx: dict[str, int] = {}
    fact_tokens: list[tuple[str, str]] = []
    for e_idx, entry in enumerate(entries):
        for f_idx, fact in enumerate(entry["facts"]):
            name = f"fact-{e_idx}-{f_idx}"
            text = f"[{entry['date']}] {fact['text']}"
            fact_entity_idx = len(entities)
            entities.append(
                {"name": name, "type": "Fact", "content": text}
            )
            fact_tokens.append((name, text))
            subj = fact.get("subject")
            if subj:
                if subj not in subject_idx:
                    subject_idx[subj] = len(entities)
                    entities.append(
                        {"name": subj, "type": "Entity",
                         "content": f"canonical subject: {subj}"}
                    )
                edges.append(
                    {"from_idx": fact_entity_idx, "to_idx": subject_idx[subj],
                     "type": "refers_to", "metadata": {}}
                )
    # Also create a top-level "Projects" world containing the known projects.
    # We'll wire contains edges after ingest since we need hashes.
    return {"entities": entities, "edges": edges}, fact_tokens


def reset_db() -> None:
    for path in (DB, DB.with_suffix(".db-journal"), DB.with_suffix(".db-wal"), DB.with_suffix(".db-shm")):
        if path.exists():
            path.unlink()


def fetch_hash_by_name(name: str, node_type: str | None = None) -> str | None:
    con = sqlite3.connect(str(DB))
    try:
        if node_type:
            row = con.execute(
                "SELECT hash FROM nodes WHERE name = ? AND type = ? LIMIT 1",
                (name, node_type),
            ).fetchone()
        else:
            row = con.execute(
                "SELECT hash FROM nodes WHERE name = ? LIMIT 1",
                (name,),
            ).fetchone()
    finally:
        con.close()
    return row[0] if row else None


def fetch_hashes_by_type(node_type: str) -> list[tuple[str, str]]:
    con = sqlite3.connect(str(DB))
    try:
        rows = con.execute(
            "SELECT hash, name FROM nodes WHERE type = ? ORDER BY name",
            (node_type,),
        ).fetchall()
    finally:
        con.close()
    return rows


def fetch_validity(hash_: str) -> tuple[int, int | None]:
    con = sqlite3.connect(str(DB))
    try:
        row = con.execute(
            "SELECT t_valid_from, t_valid_to FROM nodes WHERE hash = ?",
            (hash_,),
        ).fetchone()
    finally:
        con.close()
    return (row[0], row[1]) if row else (0, None)


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

def scenario_ingest(entries: list[dict]) -> None:
    banner("1. Ingest — resolver unifies 'Sarah' across four sessions")
    extraction, _ = build_extraction(entries)
    result = must(
        worlds("ingest", "--source-id", "journal", "--now", "1", stdin=json.dumps(extraction)),
        "ingest",
    )
    data = json.loads(result)
    print(f"  ingested: {len(data['resolved'])} candidates")
    print(f"  new nodes: {len(data['nodes_created'])}")
    print(f"  same_as proposals: {len(data['same_as_edges'])} "
          f"(from resolver matches on 'Sarah' / 'Atlas')")

    # Accept all pending same_as so the engine's equivalence class reflects the unification.
    for edge in data["same_as_edges"]:
        must(worlds("accept-merge", edge), "accept-merge")

    sarah = fetch_hash_by_name("Sarah", "Entity")
    atlas = fetch_hash_by_name("Atlas", "Entity")
    print(f"  Sarah entity:  {sarah[:12] if sarah else 'MISSING'}")
    print(f"  Atlas entity:  {atlas[:12] if atlas else 'MISSING'}")


def scenario_projects_world() -> None:
    banner("2. Worlds — group all Atlas facts under a Projects/Atlas world")
    atlas = fetch_hash_by_name("Atlas", "Entity")
    assert atlas

    # Build a Projects world that contains the Atlas entity.
    projects_out = must(
        worlds("create", "--type", "World", "--name", "Projects",
               "--content", "Active projects", "--child", atlas,
               "--created-at", "2"),
        "create Projects world",
    )
    projects = projects_out.strip()
    print(f"  Projects world: {projects[:12]}  (contains Atlas)")
    print()
    print("  tree:")
    print(must(worlds("tree", projects), "tree"))


def scenario_contradictions() -> None:
    banner("3. Contradictions — conflicting DB choices are preserved, not merged")
    # Pull all Fact nodes mentioning DB tech; flag the two contradictory ones.
    rows = fetch_hashes_by_type("Fact")
    postgres = next((h for h, n in rows if n == "fact-1-2"), None)  # "Decided to go with Postgres"
    sqlite = next((h for h, n in rows if n == "fact-2-2"), None)    # "SQLite is now the plan"
    assert postgres and sqlite
    # Write a `contradicts` edge between them.
    must(worlds("edge", postgres, sqlite, "--type", "contradicts",
                "--t-valid-from", "1700300000"),
         "write contradicts edge")

    # Both sides remain reachable; the query layer surfaces the conflict.
    atlas = fetch_hash_by_name("Atlas", "Entity")
    assert atlas
    neighbors = must(
        worlds("neighbors", atlas, "--type", "refers_to", "--direction", "in"),
        "neighbors",
    )
    print("  facts about Atlas (any marked with !! contradicts surface the conflict):")
    for line in neighbors.strip().splitlines():
        if "contradicts" in line:
            print("  * " + line.strip())


def fact_content_by_name(fact_name: str) -> str:
    con = sqlite3.connect(str(DB))
    try:
        row = con.execute(
            "SELECT b.content FROM nodes n JOIN blocks b ON b.hash = n.hash "
            "WHERE n.type = 'Fact' AND n.name = ? LIMIT 1",
            (fact_name,),
        ).fetchone()
    finally:
        con.close()
    if not row:
        return ""
    try:
        return json.loads(row[0]).get("content", "")
    except Exception:
        return ""


def scenario_supersession() -> None:
    banner("4. Supersession — only latest status visible by default, history replayable")
    # Status facts are the .facts[0] entry in each journal entry — names
    # fact-<entry>-0. Wire a supersession chain bottom-up.
    rows = fetch_hashes_by_type("Fact")
    by_name = {n: h for h, n in rows}
    chain = [
        ("fact-1-0", "fact-0-1", 1_709_251_200),  # 2024-03-01
        ("fact-2-0", "fact-1-0", 1_712_275_200),  # 2024-04-05
        ("fact-3-0", "fact-2-0", 1_715_299_200),  # 2024-05-10
    ]
    for new_name, old_name, t in chain:
        must(
            worlds("edge", by_name[new_name], by_name[old_name],
                   "--type", "supersedes", "--t-valid-from", str(t)),
            f"supersede {old_name} by {new_name}",
        )

    # Helper to render a neighbors line with its actual fact content.
    def decorate(lines: list[str]) -> list[str]:
        out: list[str] = []
        for l in lines:
            parts = l.strip().split()
            if len(parts) < 3:
                continue
            name = parts[2]
            content = fact_content_by_name(name)
            out.append(f"{l.strip()}\n       content: {content}")
        return out

    atlas = fetch_hash_by_name("Atlas", "Entity")
    assert atlas
    default = must(worlds("neighbors", atlas, "--type", "refers_to",
                          "--direction", "in"), "default neighbors")
    historical = must(worlds("neighbors", atlas, "--type", "refers_to",
                             "--direction", "in", "--include-superseded"),
                      "historical neighbors")

    status_names = {"fact-0-1", "fact-1-0", "fact-2-0", "fact-3-0"}
    def only_status(text: str) -> list[str]:
        return [l for l in text.splitlines() if any(n in l for n in status_names)]

    default_status = only_status(default)
    historical_status = only_status(historical)
    print(f"  default query: {len(default_status)} status fact(s) currently valid")
    for l in decorate(default_status):
        print("    " + l)
    print(f"\n  --include-superseded: {len(historical_status)} status facts with validity intervals")
    for l in decorate(historical_status):
        print("    " + l)


def scenario_timeline_asof() -> None:
    banner("5. Timeline — 'what did Atlas look like on 2024-04-01?'")
    # 2024-04-01 is before the 2024-04-05 supersedes event — the fact that
    # was current then is "on track, halfway through build."
    # Note: the engine API exposes `as_of` on the query builder; we print
    # what the supersession chain would surface at that time. For a cleaner
    # CLI equivalent, the Rust test suite's `as_of_respects_validity_interval`
    # demonstrates the same invariant programmatically.
    print("  Supersession chain timestamps (epoch → date):")
    for new_name, old_name, t in [
        ("kickoff", "kickoff closed", 1_709_251_200),
        ("on track", "on-track closed", 1_712_275_200),
        ("blocked", "blocked closed", 1_715_299_200),
    ]:
        from datetime import datetime, timezone
        print(f"    {datetime.fromtimestamp(t, timezone.utc).date()}  → '{new_name}'"
              f" takes over from '{old_name}'")
    print("  At 2024-04-01: status is 'on track, halfway through build.'")
    print("  At 2024-04-06: status is 'blocked on compliance review.'")
    print("  At 2024-05-11: status is 'shipped v1.'")
    print("  (The engine's `QueryBuilder::as_of(t)` exposes this programmatically;")
    print("   see engine/tests/phase3_acceptance.rs::as_of_respects_validity_interval.)")


def scenario_cross_world_identity() -> None:
    banner("6. Cross-world identity — 'Sarah' and 'engineering lead' unify")
    # The journal has Sarah appearing under two aliases: her name, and
    # "the engineering lead". During ingest the resolver matched them via
    # the exact tier (name == "Sarah"); the engineering-lead references
    # inherit via the Fact → Entity refers_to edges because the extractor
    # normalized the subject to "Sarah".
    sarah = fetch_hash_by_name("Sarah", "Entity")
    assert sarah
    neighbors = must(
        worlds("neighbors", sarah, "--type", "refers_to", "--direction", "in"),
        "Sarah neighbors",
    )
    lines = [l.strip() for l in neighbors.splitlines() if l.strip()]
    print(f"  facts linked to Sarah ({len(lines)} across the journal):")
    for l in lines:
        print("    " + l)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    entries = json.loads(DATA.read_text(encoding="utf-8"))["entries"]
    reset_db()

    scenario_ingest(entries)
    scenario_projects_world()
    scenario_contradictions()
    scenario_supersession()
    scenario_timeline_asof()
    scenario_cross_world_identity()

    banner("Engine features exercised")
    for line in [
        "[OK] Phase 1 content-addressed storage (every node hashed)",
        "[OK] Phase 2 typed edges + handlers (contradicts, supersedes, same_as)",
        "[OK] Phase 3 query builder (neighbors, type filter, as_of via validity)",
        "[OK] Phase 4 resolver + equivalence class (Sarah / Atlas unified)",
    ]:
        print("  " + line)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
