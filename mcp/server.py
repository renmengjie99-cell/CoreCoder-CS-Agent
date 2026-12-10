"""Day25: 最小 MCP stdio server，暴露 4 个客服工具。

协议：newline-delimited JSON-RPC 2.0 over stdin/stdout。
只做封装，不重写工具；escalate 默认拒绝，除非 MCP_ALLOW_ESCALATE=1。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corecoder.tools.cs import CS_TOOLS

PROTOCOL_VERSION = "2025-06-18"
TOOLS = {tool.name: tool for tool in CS_TOOLS}


def _result(req_id, result):
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error(req_id, code, message):
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_list():
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "inputSchema": tool.parameters,
        }
        for tool in CS_TOOLS
    ]


def _call_tool(name: str, arguments: dict):
    tool = TOOLS.get(name)
    if tool is None:
        return {"content": [{"type": "text", "text": f"unknown tool: {name}"}], "isError": True}
    if name == "escalate" and os.getenv("MCP_ALLOW_ESCALATE", "0") != "1":
        return {
            "content": [
                {
                    "type": "text",
                    "text": "escalate requires confirmation; set MCP_ALLOW_ESCALATE=1 only in a trusted demo.",
                }
            ],
            "isError": True,
        }
    try:
        text = tool.execute(**(arguments or {}))
    except Exception as exc:  # noqa: BLE001
        return {
            "content": [{"type": "text", "text": f"tool error: {type(exc).__name__}: {exc}"}],
            "isError": True,
        }
    return {"content": [{"type": "text", "text": str(text)}], "isError": False}


def handle(request: dict):
    method = request.get("method")
    req_id = request.get("id")
    params = request.get("params") or {}

    if method == "initialize":
        return _result(
            req_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "corecoder-cs", "version": "0.1"},
            },
        )
    if method == "ping":
        return _result(req_id, {})
    if method == "tools/list":
        return _result(req_id, {"tools": _tool_list()})
    if method == "tools/call":
        name = params.get("name") or ""
        arguments = params.get("arguments") or {}
        return _result(req_id, _call_tool(name, arguments))
    if method in ("notifications/initialized", "notifications/cancelled"):
        return None
    return _error(req_id, -32601, f"method not found: {method}")


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            print(json.dumps(_error(None, -32700, "parse error")), flush=True)
            continue
        response = handle(request)
        if response is not None:
            print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
