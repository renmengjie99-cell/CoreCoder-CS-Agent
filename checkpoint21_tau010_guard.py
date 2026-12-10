"""Day 21 A4：验证 tau-010 的“执行前拦截”。

用一个假的顺序 LLM 模拟：
1. 模型查订单 A1008；
2. 模型准备转人工；
3. 策略发现订单状态是 refunding，拦住 escalate；
4. 模型收到拦截结果后直接回答退款中。

不调用真实 API，也不会写真实工单。
运行：python checkpoint21_tau010_guard.py
"""

import json
import tempfile
from pathlib import Path

from corecoder.cs.service import CustomerServiceSession
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.tools import cs as cs_tools


class ScriptedLLM:
    """按顺序播放固定的 LLMResponse，避免真实模型带来的不确定性。"""

    total_prompt_tokens = 0
    total_completion_tokens = 0
    estimated_cost = None
    model = "scripted-tau010"

    def __init__(self, responses):
        self._responses = list(responses)

    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        if not self._responses:
            raise RuntimeError("ScriptedLLM ran out of responses")
        response = self._responses.pop(0)
        if on_token and response.content:
            on_token(response.content)
        return response


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    real_data = repo_root / "data" / "cs"

    with tempfile.TemporaryDirectory(prefix="cs-tau010-") as tmp:
        data_dir = Path(tmp)
        # query_order 会从 DATA_DIR 读订单；patch 后不会碰真实数据。
        (data_dir / "orders.json").write_text(
            (real_data / "orders.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        cs_tools.DATA_DIR = data_dir

        llm = ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="query_order",
                            arguments={
                                "order_id": "A1008",
                                "customer_id": "C007",
                            },
                        )
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="c2",
                            name="escalate",
                            arguments={
                                "reason": "知识库没有退款到账时效",
                                "summary": "客户 C007 询问订单 A1008 的退款进度",
                                "customer_id": "C007",
                            },
                        )
                    ]
                ),
                LLMResponse(
                    content="订单 A1008 当前状态是退款中，退款正在处理中。"
                ),
            ]
        )

        session = CustomerServiceSession(
            customer_id="C007",
            llm=llm,
            tools=cs_tools.CS_TOOLS,
            permission=Permission(allow_all=True),
            memory_enabled=False,
        )

        reply = session.ask("订单 A1008 退款进度怎么样？")

        names = [record.name for record in session.state.tool_calls]
        tickets = data_dir / "tickets.jsonl"
        ticket_lines = (
            [line for line in tickets.read_text(encoding="utf-8").splitlines() if line]
            if tickets.exists()
            else []
        )

        assert "query_order" in names, f"没有记录 query_order: {names}"
        assert "escalate" not in names, f"escalate 仍然被执行: {names}"
        assert session.state.escalated is False, "state 被错误标记为已转人工"
        assert session.state.handoff is None, "未转人工却生成了 handoff"
        assert "退款中" in reply, f"最终回复没有退款状态: {reply!r}"
        assert not ticket_lines, f"仍然创建了工单: {ticket_lines}"

        print("[PASS] tau-010: escalated=False")
        print(f"[PASS] tools={names}")
        print(f"[PASS] reply={reply}")
        print("[PASS] tickets=0")


if __name__ == "__main__":
    main()
