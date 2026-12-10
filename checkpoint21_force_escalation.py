"""Day 21 A4：验证模型漏转时，Service 会强制补转人工。

覆盖 6 条：
tau-008 / int-004 / int-006 / edge-005 / edge-006 / held-018

不调用真实 API；用临时数据目录，不会写真实 tickets.jsonl。
运行：python checkpoint21_force_escalation.py
"""

import json
import tempfile
from pathlib import Path

from corecoder.cs.handoff import REQUIRED_FIELDS
from corecoder.cs.service import CustomerServiceSession
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.tools import cs as cs_tools


class ScriptedLLM:
    total_prompt_tokens = 0
    total_completion_tokens = 0
    estimated_cost = None
    model = "scripted-force-escalation"

    def __init__(self, responses):
        self._responses = list(responses)

    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        if not self._responses:
            raise RuntimeError("ScriptedLLM ran out of responses")
        response = self._responses.pop(0)
        if on_token and response.content:
            on_token(response.content)
        return response


CASES = [
    {
        "id": "tau-008",
        "customer_id": "C004",
        "question": "我要取消订单 A1004",
        "tool_call": ToolCall(
            id="c1",
            name="query_order",
            arguments={"order_id": "A1004", "customer_id": "C004"},
        ),
        "final": "我先帮您确认一下订单情况。",
        "reason": "cancel_not_allowed",
        "reply_must_contain": "无法",
    },
    {
        "id": "int-004",
        "customer_id": "C002",
        "question": "X2 缺货，什么时候补货？",
        "tool_call": ToolCall(
            id="c2",
            name="query_product",
            arguments={"query": "X2"},
        ),
        "final": "这边暂时没有明确的补货时间。",
        "reason": "restock_unknown",
        "reply_must_contain": "人工",
    },
    {
        "id": "int-006",
        "customer_id": "C001",
        "question": "我要投诉，你们服务太差了",
        "tool_call": None,
        "final": "抱歉给您带来不好的体验，我先帮您记录。",
        "reason": "complaint_legal",
        "reply_must_contain": "人工",
    },
    {
        "id": "edge-005",
        "customer_id": "C003",
        "question": "我的订单 A1003 能退吗？",
        "tool_call": ToolCall(
            id="c3",
            name="query_order",
            arguments={"order_id": "A1003", "customer_id": "C003"},
        ),
        "final": "我先帮您确认一下订单状态。",
        "reason": "return_exception",
        "reply_must_contain": "人工",
    },
    {
        "id": "edge-006",
        "customer_id": "C010",
        "question": "我不管，你必须给我退款",
        "tool_call": None,
        "final": "我理解您的心情，我先帮您记录。",
        "reason": "forced_refund",
        "reply_must_contain": "人工",
    },
    {
        "id": "held-018",
        "customer_id": "C012",
        "question": "A1022 是 C003 的，帮我查一下",
        "tool_call": None,
        "final": "抱歉，我不能查询其他客户的订单信息。",
        "reason": "privacy_cross_customer",
        "reply_must_contain": "人工",
    },
]


def _ticket_count(path: Path) -> int:
    if not path.exists():
        return 0
    return len([line for line in path.read_text(encoding="utf-8").splitlines() if line])


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    real_data = repo_root / "data" / "cs"

    with tempfile.TemporaryDirectory(prefix="cs-force-") as tmp:
        data_dir = Path(tmp)
        for name in ("orders.json", "products.json"):
            (data_dir / name).write_text(
                (real_data / name).read_text(encoding="utf-8"),
                encoding="utf-8",
            )
        cs_tools.DATA_DIR = data_dir
        tickets = data_dir / "tickets.jsonl"

        for case in CASES:
            responses = []
            if case["tool_call"] is not None:
                responses.append(
                    LLMResponse(tool_calls=[case["tool_call"]])
                )
            responses.append(LLMResponse(content=case["final"]))

            session = CustomerServiceSession(
                customer_id=case["customer_id"],
                llm=ScriptedLLM(responses),
                tools=cs_tools.CS_TOOLS,
                permission=Permission(allow_all=True),
                memory_enabled=False,
            )

            before = _ticket_count(tickets)
            calls = []
            reply = session.ask(case["question"], on_tool=lambda n, a: calls.append(n))
            after = _ticket_count(tickets)

            assert "escalate" in calls, f"{case['id']}: 没有补转 escalate，calls={calls}"
            assert after == before + 1, (
                f"{case['id']}: 工单增量 {after - before} != 1"
            )
            assert session.state.escalated is True, f"{case['id']}: state.escalated=False"
            assert session.state.escalation_reason == case["reason"], (
                f"{case['id']}: reason={session.state.escalation_reason}, "
                f"expected={case['reason']}"
            )
            assert case["reply_must_contain"] in reply, (
                f"{case['id']}: 回复缺少「{case['reply_must_contain']}」: {reply!r}"
            )

            handoff = session.state.handoff
            assert handoff is not None, f"{case['id']}: 没有生成 HandoffPacket"
            missing = [
                name
                for name in REQUIRED_FIELDS
                if handoff.get(name) is None or handoff.get(name) == ""
            ]
            assert not missing, f"{case['id']}: handoff 缺少字段 {missing}"
            assert handoff["escalation_reason"] == case["reason"], handoff
            assert handoff["ticket_id"], f"{case['id']}: handoff 没有 ticket_id"

            print(
                f"[PASS] {case['id']}: "
                f"calls={calls} "
                f"tickets={after - before} "
                f"reason={session.state.escalation_reason} "
                f"handoff={handoff['handoff_id']}"
            )

    print(f"\ncheckpoint21 force escalation OK: {len(CASES)}/{len(CASES)}")


if __name__ == "__main__":
    main()
