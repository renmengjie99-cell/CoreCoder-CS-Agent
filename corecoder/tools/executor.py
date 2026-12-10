"""Day25: 工具执行器最小版。

规则：
- side_effect=False 且 read_only=True 的工具可以并发；
- 写/危险工具严格串行，保持输入顺序；
- 单工具超时返回结构化错误，不抛出；
- 结果按原 tool_calls 顺序回填。

注意：线程无法强杀；超时后不再等待，后台线程可能继续跑完。
"""

from __future__ import annotations

import concurrent.futures
import json
from dataclasses import dataclass

from .base import Tool


@dataclass
class ToolMeta:
    name: str
    side_effect: bool
    read_only: bool
    timeout_s: float

    @classmethod
    def from_tool(cls, tool: Tool) -> "ToolMeta":
        return cls(
            name=tool.name,
            side_effect=bool(getattr(tool, "side_effect", True)),
            read_only=bool(getattr(tool, "read_only", False)),
            timeout_s=float(getattr(tool, "timeout_s", 30.0)),
        )


def _error(code: str, message: str) -> str:
    return json.dumps(
        {"ok": False, "error_code": code, "message": message, "data": None},
        ensure_ascii=False,
    )


def _run_one(tool: Tool, arguments: dict) -> str:
    try:
        return str(tool.execute(**(arguments or {})))
    except Exception as exc:  # noqa: BLE001
        return _error("TOOL_ERROR", f"{type(exc).__name__}: {exc}")


def execute_tools(tool_calls, tools: dict[str, Tool], max_workers: int = 4) -> list[str]:
    """按只读并发/写串行执行，返回与 tool_calls 对齐的结果。"""
    metas = [ToolMeta.from_tool(tools[tc.name]) for tc in tool_calls]
    results: list[str | None] = [None] * len(tool_calls)

    read_indices = [
        i for i, meta in enumerate(metas) if meta.read_only and not meta.side_effect
    ]
    write_indices = [i for i in range(len(tool_calls)) if i not in read_indices]

    if read_indices:
        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, min(max_workers, len(read_indices)))
        )
        futures = {
            i: pool.submit(_run_one, tools[tool_calls[i].name], tool_calls[i].arguments)
            for i in read_indices
        }
        for i, future in futures.items():
            try:
                results[i] = future.result(timeout=metas[i].timeout_s)
            except concurrent.futures.TimeoutError:
                results[i] = _error(
                    "TOOL_TIMEOUT",
                    f"{tool_calls[i].name} timed out after {metas[i].timeout_s}s",
                )
        pool.shutdown(wait=False, cancel_futures=True)

    for i in write_indices:
        tool = tools[tool_calls[i].name]
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(_run_one, tool, tool_calls[i].arguments)
        try:
            results[i] = future.result(timeout=metas[i].timeout_s)
        except concurrent.futures.TimeoutError:
            results[i] = _error(
                "TOOL_TIMEOUT",
                f"{tool_calls[i].name} timed out after {metas[i].timeout_s}s",
            )
        pool.shutdown(wait=False, cancel_futures=True)

    return [r if r is not None else _error("TOOL_ERROR", "missing result") for r in results]
