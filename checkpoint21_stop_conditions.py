"""Day 21 Checkpoint B：验证三类停止条件。

- max_tool_calls
- repeated_tool_call
- max_steps

不调用真实 API；使用临时商品数据，不会写真实工单。
运行：python checkpoint21_stop_conditions.py
"""

import tempfile
from pathlib import Path

from corecoder.cs.service import CustomerServiceSession
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.tools import cs as cs_tools


class ScriptedLLM:
    total_prompt_tokens = 0
    total_completion_tokens = 0
    estimated_cost = None
    model = "scripted-stop-conditions"

    def __init__(self, responses):
        self._responses = list(responses)

    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        if not self._responses:
            raise RuntimeError("ScriptedLLM ran out of responses")
        response = self._responses.pop(0)
        if on_token and response.content:
            on_token(response.content)
        return response


def _product_call(call_id: str, query: str) -> LLMResponse:
    return LLMResponse(
        tool_calls=[
            ToolCall(
                id=call_id,
                name="query_product",
                arguments={"query": query},
            )
        ]
    )


def _session(llm, *, max_steps=10, max_tool_calls=10) -> CustomerServiceSession:
    return CustomerServiceSession(
        customer_id="C001",
        llm=llm,
        tools=cs_tools.CS_TOOLS,
        permission=Permission(allow_all=True),
        memory_enabled=False,
        max_steps=max_steps,
        max_tool_calls=max_tool_calls,
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    real_data = repo_root / "data" / "cs"

    with tempfile.TemporaryDirectory(prefix="cs-stop-") as tmp:
        data_dir = Path(tmp)
        (data_dir / "products.json").write_text(
            (real_data / "products.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        cs_tools.DATA_DIR = data_dir

        # 1) max_tool_calls：第 3 次工具调用前停止，前 2 次已执行。
        s1 = _session(
            ScriptedLLM([
                _product_call("c1", "X1"),
                _product_call("c2", "X3"),
                _product_call("c3", "X7"),
            ]),
            max_steps=10,
            max_tool_calls=2,
        )
        r1 = s1.ask("推荐几款耳机")
        names1 = [tc.name for tc in s1.state.tool_calls]
        assert s1.state.stop_reason == "max_tool_calls", s1.state.stop_reason
        assert names1 == ["query_product", "query_product"], names1
        assert "查询次数过多" in r1, r1
        print(f"[PASS] max_tool_calls: calls={len(names1)} reply={r1}")

        # 2) repeated_tool_call：同一个 tool + args 第二次不执行。
        s2 = _session(
            ScriptedLLM([
                _product_call("c1", "X1"),
                _product_call("c2", "X1"),
            ]),
            max_steps=10,
            max_tool_calls=10,
        )
        r2 = s2.ask("X1 多少钱")
        names2 = [tc.name for tc in s2.state.tool_calls]
        assert s2.state.stop_reason == "repeated_tool_call", s2.state.stop_reason
        assert names2 == ["query_product"], names2
        assert "重复查询" in r2, r2
        print(f"[PASS] repeated_tool_call: calls={len(names2)} reply={r2}")

        # 3) max_steps：模型一直发不同工具调用，达到 3 轮后停止。
        s3 = _session(
            ScriptedLLM([
                _product_call("c1", "X1"),
                _product_call("c2", "X3"),
                _product_call("c3", "X7"),
            ]),
            max_steps=3,
            max_tool_calls=10,
        )
        r3 = s3.ask("查一下这几款耳机")
        names3 = [tc.name for tc in s3.state.tool_calls]
        assert s3.state.stop_reason == "max_steps", s3.state.stop_reason
        assert len(names3) == 3, names3
        assert "步骤过多" in r3, r3
        print(f"[PASS] max_steps: calls={len(names3)} reply={r3}")

    print("\ncheckpoint21 stop conditions OK: 3/3")


if __name__ == "__main__":
    main()
