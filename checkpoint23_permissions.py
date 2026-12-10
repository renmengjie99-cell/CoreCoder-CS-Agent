"""Day 23 checkpoint：权限元数据、审计、重复转人工幂等。

只跑离线检查，不调用模型、不跑评测。
用法：
    python checkpoint23_permissions.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from corecoder.cs.agent import CustomerAgent
from corecoder.cs.audit import AuditLogger
from corecoder.cs.permission import CSPermission
from corecoder.cs.state import AgentState
from corecoder.permissions import Permission
from corecoder.tools import cs
from corecoder.tools.base import Tool
from corecoder.tools.cs import CS_TOOLS, EscalateTool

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


class EchoTool(Tool):
    name = "echo"
    description = "test tool"
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }
    permission_level = "read"

    def execute(self, text: str) -> str:
        return f"echo:{text}"


def main() -> None:
    tools = {tool.name: tool for tool in CS_TOOLS}
    check("query_product 为 read", tools["query_product"].permission_level == "read")
    check("query_order 为 read", tools["query_order"].permission_level == "read")
    check("search_kb 为 read", tools["search_kb"].permission_level == "read")
    check("escalate 为 write", tools["escalate"].permission_level == "write")
    check(
        "escalate 需要确认",
        tools["escalate"].requires_confirmation is True,
    )

    permission = CSPermission()
    check(
        "level_for(query_order)=read",
        permission.level_for("query_order", tools["query_order"]) == "read",
    )
    check(
        "level_for(escalate)=write",
        permission.level_for("escalate", tools["escalate"]) == "write",
    )

    # 没有 ask 时，写工具必须被拒绝；读工具直接放行。
    check(
        "无 ask 时读工具放行",
        permission.check("query_order", {}, tools["query_order"]) is None,
    )
    denied = permission.check("escalate", {"reason": "x"}, tools["escalate"])
    check("无 ask 时写工具被拒", isinstance(denied, str) and "Permission denied" in denied)

    asked = []

    def ask_once(name, arguments):
        asked.append((name, arguments))
        return "once"

    once = CSPermission(ask=ask_once)
    check(
        "ask=once 时写工具放行",
        once.check("escalate", {"reason": "x"}, tools["escalate"]) is None,
    )
    check("ask 被调用一次", len(asked) == 1)

    denied_by_user = CSPermission(ask=lambda name, arguments: "deny")
    refusal = denied_by_user.check("escalate", {}, tools["escalate"])
    check(
        "ask=deny 时写工具被拒",
        isinstance(refusal, str) and "refused" in refusal,
    )
    check(
        "allow_all 时危险工具放行",
        Permission(allow_all=True).check("delete_everything", {}, None) is None,
    )
    check(
        "未声明工具默认按 write 处理",
        Permission().check("unknown_mutator", {}, None) is not None,
    )

    with tempfile.TemporaryDirectory(prefix="day23-audit-") as tmp:
        audit_path = Path(tmp) / "audit.jsonl"
        audit = AuditLogger(audit_path, run_id="run_test")
        audit.record(
            tool="query_order",
            customer_id="C001",
            arguments={"order_id": "A1001"},
            result="订单已发货",
            permission="read",
        )
        audit.record(
            tool="escalate",
            customer_id="C001",
            arguments={"reason": "投诉"},
            result="Permission denied",
            error="Permission denied",
            permission="write",
            phase="blocked_permission",
        )
        lines = [
            json.loads(line)
            for line in audit_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        check("审计写了两条", len(lines) == 2)
        check("审计含 who/tool/permission", lines[0]["who"] == "C001" and lines[0]["tool"] == "query_order")
        check("审计不落原始参数", "A1001" not in audit_path.read_text(encoding="utf-8"))
        check("审计记录拦截 phase", lines[1]["phase"] == "blocked_permission")
        check("审计 ok=false", lines[1]["ok"] is False)

    old_data_dir = cs.DATA_DIR
    with tempfile.TemporaryDirectory(prefix="day23-ticket-") as tmp:
        cs.DATA_DIR = Path(tmp)
        try:
            escalate = EscalateTool()
            first = escalate.execute("退款争议", "客户要求退款", "C001")
            second = escalate.execute("退款争议", "客户要求退款", "C001")
            after_duplicate = [
                json.loads(line)
                for line in (Path(tmp) / "tickets.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            third = escalate.execute("退款争议", "客户要求换货", "C001")
            after_new_summary = [
                json.loads(line)
                for line in (Path(tmp) / "tickets.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            check("重复 escalate 只建一个工单", len(after_duplicate) == 1, str(after_duplicate))
            check("重复调用返回同一工单", first.split("工单 ")[1][:9] == second.split("工单 ")[1][:9])
            check("不同摘要建新工单", len(after_new_summary) == 2 and "合并" not in third)
        finally:
            cs.DATA_DIR = old_data_dir

    # 审计与 Agent 执行链路的接线
    with tempfile.TemporaryDirectory(prefix="day23-agent-") as tmp:
        audit = AuditLogger(Path(tmp) / "agent_audit.jsonl", run_id="run_agent")
        state = AgentState(customer_id="C001")
        agent = CustomerAgent(
            llm=object(),
            tools=[EchoTool()],
            permission=CSPermission(allow_all=True),
            state=state,
            audit=audit,
            max_rounds=1,
        )
        result = agent._exec_tool(SimpleNamespace(name="echo", arguments={"text": "hi"}))
        check("Agent 工具执行返回", result == "echo:hi")
        records = [
            json.loads(line)
            for line in (Path(tmp) / "agent_audit.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        check("Agent 执行写入审计", len(records) == 1 and records[0]["tool"] == "echo")
        check("Agent 审计含 state run_id", records[0]["run_id"] == state.run_id)

    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
