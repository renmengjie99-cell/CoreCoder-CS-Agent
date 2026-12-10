"""Day 21 Checkpoint C：验证 HandoffPacket 的字段、脱敏和完整性。

不调用真实 API，也不访问网络。
运行：python checkpoint21_handoff.py
"""

import json
import tempfile
from pathlib import Path

from corecoder.cs.handoff import build_handoff_packet
from corecoder.cs.service import CustomerServiceSession
from corecoder.cs.state import AgentState
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.tools import cs as cs_tools


class ScriptedLLM:
    total_prompt_tokens = 0
    total_completion_tokens = 0
    estimated_cost = None
    model = "scripted-handoff"

    def __init__(self, responses):
        self._responses = list(responses)

    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        if not self._responses:
            raise RuntimeError("ScriptedLLM ran out of responses")
        response = self._responses.pop(0)
        if on_token and response.content:
            on_token(response.content)
        return response


def _order_state() -> AgentState:
    state = AgentState(
        run_id="run_handoff_001",
        customer_id="C004",
        current_user_text="我要取消订单 A1004，手机号 13812345678",
    )
    state.add_tool_call(
        "query_order",
        {"order_id": "A1004", "customer_id": "C004"},
        result=json.dumps(
            {
                "order_id": "A1004",
                "customer_id": "C004",
                "status": "delivered",
                "status_label": "已签收",
                "returnable": True,
                "logistics": "圆通 YT112233",
            },
            ensure_ascii=False,
        ),
    )
    state.add_tool_call(
        "query_product",
        {"query": "X4"},
        result=json.dumps(
            [{"sku": "X4", "name": "X4 入门有线耳机", "price": 99, "stock": 50}],
            ensure_ascii=False,
        ),
    )
    state.add_tool_call(
        "escalate",
        {"reason": "cancel_not_allowed", "summary": "客户要求取消已签收订单"},
        result="已创建工单 Te9a6554f，请告知客户人工客服会尽快联系。",
    )
    state.add_citation("KB#return-policy-0")
    state.memory_facts = [
        {
            "kind": "commitment",
            "key": "reply_time",
            "value": "承诺 48 小时内回复",
        }
    ]
    state.escalated = True
    state.escalation_reason = "cancel_not_allowed"
    return state


def main() -> None:
    packet = build_handoff_packet(_order_state())
    data = packet.to_dict()

    assert packet.complete, packet.missing_required()
    assert packet.handoff_id.startswith("ho-")
    assert packet.run_id == "run_handoff_001"
    assert packet.customer_id == "C004"
    assert "手机号已脱敏" in packet.goal
    assert "13812345678" not in packet.goal
    assert packet.entities.get("order_id") == "A1004"
    assert packet.entities.get("sku") == "X4"
    assert any("A1004" in item for item in packet.findings)
    assert any("已签收" in item for item in packet.findings)
    assert any("可退换：是" in item for item in packet.findings)
    assert any("X4" in item for item in packet.findings)
    assert packet.promises == ["承诺 48 小时内回复"]
    assert packet.citations == ["KB#return-policy-0"]
    assert packet.recommended_action.startswith("人工核实订单是否可取消")
    assert packet.escalation_reason == "cancel_not_allowed"
    assert packet.ticket_id == "Te9a6554f"
    assert packet.created_at
    assert "messages" not in data
    print("[PASS] order handoff:", packet.handoff_id)
    print("[PASS] goal:", packet.goal)
    print("[PASS] entities:", packet.entities)
    print("[PASS] ticket:", packet.ticket_id)

    # 投诉类可能没有订单实体，空 entities/findings 不应导致“不完整”。
    complaint = AgentState(
        run_id="run_handoff_002",
        customer_id="C001",
        current_user_text="我要投诉，你们服务太差了",
    )
    complaint.add_tool_call(
        "escalate",
        {"reason": "complaint_legal", "summary": "客户投诉服务"},
        result="已创建工单 T1234abcd，请告知客户人工客服会尽快联系。",
    )
    complaint.escalated = True
    complaint.escalation_reason = "complaint_legal"
    complaint_packet = build_handoff_packet(complaint)

    assert complaint_packet.complete, complaint_packet.missing_required()
    assert complaint_packet.entities == {}
    assert complaint_packet.findings == []
    assert complaint_packet.ticket_id == "T1234abcd"
    assert complaint_packet.recommended_action.startswith("人工安抚客户")
    print("[PASS] complaint handoff:", complaint_packet.handoff_id)

    # 模型自己调用 escalate 时，Service 也要生成 handoff。
    repo_root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="cs-handoff-") as tmp:
        data_dir = Path(tmp)
        (data_dir / "orders.json").write_text(
            (repo_root / "data" / "cs" / "orders.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        cs_tools.DATA_DIR = data_dir

        llm = ScriptedLLM([
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="query_order",
                        arguments={"order_id": "A1004", "customer_id": "C004"},
                    )
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="escalate",
                        arguments={
                            "reason": "cancel_not_allowed",
                            "summary": "客户要求取消已签收订单",
                            "customer_id": "C004",
                        },
                    )
                ]
            ),
            LLMResponse(content="已为您转人工处理。"),
        ])
        session = CustomerServiceSession(
            customer_id="C004",
            llm=llm,
            tools=cs_tools.CS_TOOLS,
            permission=Permission(allow_all=True),
            memory_enabled=False,
        )
        calls = []
        session.ask("我要取消订单 A1004", on_tool=lambda n, a: calls.append(n))
        handoff = session.state.handoff

        assert "escalate" in calls, calls
        assert session.state.escalated is True
        assert handoff is not None
        assert handoff["escalation_reason"] == "cancel_not_allowed"
        assert handoff["ticket_id"], handoff
        assert handoff["entities"].get("order_id") == "A1004"
        print("[PASS] model escalation handoff:", handoff["handoff_id"])

    print("\ncheckpoint21 handoff OK: 3/3")


if __name__ == "__main__":
    main()
