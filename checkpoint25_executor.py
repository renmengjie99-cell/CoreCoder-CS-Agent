"""Day25 checkpoint：只读并发 / 写串行 / 超时 / 结果顺序。"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

from corecoder.tools.base import Tool
from corecoder.tools.executor import execute_tools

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


class ReadTool(Tool):
    name = "read"
    description = "read"
    parameters = {"type": "object", "properties": {}}
    side_effect = False
    read_only = True
    timeout_s = 1.0
    active = 0
    max_active = 0
    lock = threading.Lock()

    def execute(self, tag: str = "") -> str:
        with self.lock:
            type(self).active += 1
            type(self).max_active = max(type(self).max_active, type(self).active)
        try:
            time.sleep(0.08)
            return f"read:{tag}"
        finally:
            with self.lock:
                type(self).active -= 1


class WriteTool(Tool):
    name = "write"
    description = "write"
    parameters = {"type": "object", "properties": {}}
    side_effect = True
    read_only = False
    timeout_s = 1.0
    active = 0
    max_active = 0
    lock = threading.Lock()

    def execute(self, tag: str = "") -> str:
        with self.lock:
            type(self).active += 1
            type(self).max_active = max(type(self).max_active, type(self).active)
        try:
            time.sleep(0.08)
            return f"write:{tag}"
        finally:
            with self.lock:
                type(self).active -= 1


class SlowTool(Tool):
    name = "slow"
    description = "slow"
    parameters = {"type": "object", "properties": {}}
    side_effect = False
    read_only = True
    timeout_s = 0.05

    def execute(self) -> str:
        time.sleep(0.3)
        return "late"


class BoomTool(Tool):
    name = "boom"
    description = "boom"
    parameters = {"type": "object", "properties": {}}
    side_effect = False
    read_only = True
    timeout_s = 1.0

    def execute(self) -> str:
        raise ValueError("boom")


def main() -> None:
    tools = {t.name: t for t in (ReadTool(), WriteTool(), SlowTool(), BoomTool())}

    calls = [
        SimpleNamespace(name="read", arguments={"tag": "r1"}),
        SimpleNamespace(name="read", arguments={"tag": "r2"}),
        SimpleNamespace(name="write", arguments={"tag": "w1"}),
        SimpleNamespace(name="write", arguments={"tag": "w2"}),
    ]
    out = execute_tools(calls, tools)
    check("结果顺序正确", out == ["read:r1", "read:r2", "write:w1", "write:w2"], str(out))
    check("只读工具并发", ReadTool.max_active >= 2, f"max_active={ReadTool.max_active}")
    check("写工具串行", WriteTool.max_active == 1, f"max_active={WriteTool.max_active}")

    timeout = execute_tools([SimpleNamespace(name="slow", arguments={})], tools)[0]
    payload = json.loads(timeout)
    check("超时返回结构化错误", payload.get("error_code") == "TOOL_TIMEOUT", timeout)

    boom = execute_tools([SimpleNamespace(name="boom", arguments={})], tools)[0]
    payload = json.loads(boom)
    check("异常转结构化错误", payload.get("error_code") == "TOOL_ERROR", boom)

    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
