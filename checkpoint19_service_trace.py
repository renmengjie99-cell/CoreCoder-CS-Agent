import json
import tempfile
from pathlib import Path

import corecoder.tools.cs as cs
from corecoder.cs.service import CustomerServiceSession
from corecoder.cs.trace import TraceLogger
from corecoder.tools.cs import CS_TOOLS

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    cs.DATA_DIR = tmp_path
    trace_path = tmp_path / "trace.jsonl"
    trace = TraceLogger(trace_path, run_id="run_service_test")

    session = CustomerServiceSession(
        customer_id="C900",
        llm=object(),
        tools=CS_TOOLS,
        allow_kb=True,
        escalation_guard=False,
        trace=trace,
    )

    def fake_chat(text, on_tool=None, **kwargs):
        on_tool("search_kb", {"query": "保修", "top_k": 3})
        return "normal reply"

    session.agent.chat = fake_chat
    reply = session.ask("保修怎么申请？")
    assert reply == "normal reply"

    lines = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    events = [line["event"] for line in lines]
    assert "tool_call" in events
    assert "final" in events
    assert "normal reply" not in trace_path.read_text(encoding="utf-8")

    tool_record = next(line for line in lines if line["event"] == "tool_call")
    assert tool_record["tool"] == "search_kb"
    assert tool_record["arg_keys"] == ["query", "top_k"]
    assert len(tool_record["args_hash"]) == 16

    # privacy guard -> escalation + tool_call + final
    trace2 = TraceLogger(trace_path, run_id="run_guard_test")
    session2 = CustomerServiceSession(
        customer_id="C900",
        llm=object(),
        tools=CS_TOOLS,
        allow_kb=True,
        escalation_guard=True,
        trace=trace2,
    )

    def refuse(text, on_tool=None, **kwargs):
        return "抱歉，不能查询别人的订单。"

    session2.agent.chat = refuse
    session2.ask("能帮我查一下别人的订单吗？")

    lines = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    guard_lines = [line for line in lines if line["run_id"] == "run_guard_test"]
    guard_events = [line["event"] for line in guard_lines]
    assert "tool_call" in guard_events
    assert "escalation" in guard_events
    assert "final" in guard_events
    escalation = next(line for line in guard_lines if line["event"] == "escalation")
    assert escalation["source"] == "privacy_guard"
    assert escalation["ticket"].startswith("T")
    assert "别人的订单" not in trace_path.read_text(encoding="utf-8")

print("checkpoint19 service trace OK")
