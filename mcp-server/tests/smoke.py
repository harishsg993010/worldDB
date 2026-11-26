"""Sequential MCP smoke test — each call waits for its response before the
next is sent. Runs the vgw-mcp binary over stdio and exercises all 9 tools.

Usage:  python mcp-server/tests/smoke.py
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
BIN = (
    ROOT / "target" / "debug" / "vgw-mcp.exe"
    if (ROOT / "target" / "debug" / "vgw-mcp.exe").exists()
    else ROOT / "target" / "debug" / "vgw-mcp"
)


class Client:
    def __init__(self, db: pathlib.Path):
        self.proc = subprocess.Popen(
            [str(BIN), "--db", str(db), "stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            encoding="utf-8",
        )
        self._id = 0

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    def notify(self, method: str, params: dict | None = None) -> None:
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        assert self.proc.stdin
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def call(self, method: str, params: dict | None = None) -> dict:
        rid = self._next_id()
        msg = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(
                    f"server died: {self.proc.stderr.read() if self.proc.stderr else ''}"
                )
            resp = json.loads(line)
            if resp.get("id") == rid:
                return resp

    def close(self) -> None:
        assert self.proc.stdin
        self.proc.stdin.close()
        self.proc.wait(timeout=5)


def tool(c: Client, name: str, args: dict) -> dict:
    resp = c.call("tools/call", {"name": name, "arguments": args})
    if "error" in resp:
        raise RuntimeError(f"{name} error: {resp['error']}")
    sc = resp.get("result", {}).get("structuredContent")
    return sc or {}


def section(label: str) -> None:
    print(f"\n--- {label}")


def main() -> int:
    if not BIN.exists():
        print(f"build first: cargo build -p vgw-mcp", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory() as d:
        db = pathlib.Path(d) / "smoke.db"
        c = Client(db)
        try:
            section("initialize")
            init = c.call(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "smoke", "version": "0.1"},
                },
            )
            print("  server:", init["result"]["serverInfo"])
            c.notify("notifications/initialized")

            section("memory_write x 3 (alice)")
            r1 = tool(c, "memory_write", {
                "content": "Alice prefers Python over JavaScript",
                "user_id": "alice",
            })
            print("  id =", r1["memory_id"][:12], "scopes =", r1["scopes"],
                  "outcome =", r1["resolver_outcome"])
            r2 = tool(c, "memory_write", {
                "content": "Alice ships frontend bugs on Fridays",
                "user_id": "alice",
            })
            print("  id =", r2["memory_id"][:12])
            r3 = tool(c, "memory_write", {
                "content": "Bob prefers Go for backend services",
                "user_id": "bob",
            })
            print("  id =", r3["memory_id"][:12])

            section("memory_list (alice)")
            listed = tool(c, "memory_list", {"user_id": "alice"})
            for m in listed["memories"]:
                print(f"  {m['hash'][:12]}  {m['content']}")

            section("memory_recall (alice, 'programming languages')")
            rec = tool(c, "memory_recall", {
                "query": "programming languages",
                "user_id": "alice",
                "limit": 3,
            })
            for m in rec["memories"]:
                print(f"  {m['hash'][:12]}  {m['content']}")

            section("memory_read (first memory)")
            read = tool(c, "memory_read", {"memory_id": r1["memory_id"]})
            print(f"  {read['hash'][:12]}  {read['content']}")

            section("memory_amend (r2 -> 'now Wednesdays')")
            amended = tool(c, "memory_amend", {
                "memory_id": r2["memory_id"],
                "content": "Alice ships frontend bugs on Wednesdays now",
            })
            print("  previous:", amended["previous_memory_id"][:12])
            print("  new:     ", amended["new_memory_id"][:12])

            section("memory_list (alice, after amend — should show 2 current)")
            listed = tool(c, "memory_list", {"user_id": "alice"})
            for m in listed["memories"]:
                print(f"  {m['hash'][:12]}  {m['content']}")

            section("memory_list_scopes")
            scopes = tool(c, "memory_list_scopes", {})
            for s in scopes["scopes"]:
                print(f"  {s['kind']:5} {s['id']:10} {s['hash'][:12]}")

            section("memory_retire (r1)")
            retired = tool(c, "memory_retire", {"memory_id": r1["memory_id"]})
            print("  retired:", retired["retired_memory_id"][:12],
                  "at", retired["t_valid_to"])

            section("memory_list (alice, default — retired hidden)")
            listed = tool(c, "memory_list", {"user_id": "alice"})
            print(f"  visible memories: {len(listed['memories'])}")
            for m in listed["memories"]:
                print(f"    {m['hash'][:12]}  {m['content']}")

            section("memory_list (alice, include_retired)")
            listed = tool(c, "memory_list",
                          {"user_id": "alice", "include_retired": True})
            print(f"  with retired: {len(listed['memories'])}")

            section("memory_retire_all (bob)")
            retired_all = tool(c, "memory_retire_all", {"user_id": "bob"})
            print("  retired:", retired_all["retired"], "memories")

            section("memory_purge_scope (bob, missing confirm)")
            resp = c.call("tools/call", {
                "name": "memory_purge_scope",
                "arguments": {"user_id": "bob"},
            })
            print("  expected invalid_params:", "error" in resp or
                  resp.get("result", {}).get("isError"))

            section("memory_purge_scope (bob, confirm='yes')")
            purged = tool(c, "memory_purge_scope",
                          {"user_id": "bob", "confirm": "yes"})
            print("  scopes:", purged["retired_scopes"],
                  "memories:", purged["retired_memories"])

            print("\nall 9 tools exercised OK")
            return 0
        finally:
            c.close()


if __name__ == "__main__":
    sys.exit(main())
