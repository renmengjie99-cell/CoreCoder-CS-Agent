"""Day25 checkpoint：MCP stdio server tools/list + tools/call。

不调用模型；search_kb 用 keyword backend。
用法：
    python checkpoint25_mcp.py
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PASS = 0
FAIL = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"PASS  {name}")
    else:
        FAIL += 1
        print(f"FAIL  {name}  {detail}")


def main() -> None:
    env = dict(os.environ)
    env["CS_KB_BACKEND"] = "keyword"
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "mcp" / "server.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=ROOT,
        env=env,
    )
    lines: queue.Queue[str] = queue.Queue()

    def reader():
        for line in proc.stdout:
            lines.put(line)
        lines.put("")

    threading.Thread(target=reader, daemon=True).start()

    def request(payload: dict) -> dict:
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        line = lines.get(timeout=10)
        if not line:
            raise RuntimeError("server closed stdout")
        return json.loads(line)

    try:
        init = request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "checkpoint", "version": "0.1"},
                },
            }
        )
        check("initialize 返回 serverInfo", init.get("result", {}).get("serverInfo", {}).get("name") == "corecoder-cs")

        listed = request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tools = listed.get("result", {}).get("tools", [])
        check("tools/list 有 4 个工具", len(tools) == 4, str([t.get("name") for t in tools]))
        names = {t.get("name") for t in tools}
        check("4 个工具名齐全", names == {"query_product", "query_order", "search_kb", "escalate"}, str(names))

        called = request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "query_product", "arguments": {"query": "X1"}},
            }
        )
        content = called.get("result", {}).get("content", [{}])[0].get("text", "")
        check("query_product 可调用", "X1" in content and called.get("result", {}).get("isError") is False, content[:200])

        kb = request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "search_kb", "arguments": {"query": "发货时间", "top_k": 2}},
            }
        )
        kb_text = kb.get("result", {}).get("content", [{}])[0].get("text", "")
        check("search_kb 可调用", "48" in kb_text or "shipping" in kb_text.lower(), kb_text[:200])

        esc = request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "escalate", "arguments": {"reason": "test", "summary": "test"}},
            }
        )
        check("escalate 默认拒绝", esc.get("result", {}).get("isError") is True, str(esc)[:200])

        unknown = request(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "nope", "arguments": {}},
            }
        )
        check("未知工具返回 isError", unknown.get("result", {}).get("isError") is True)
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
