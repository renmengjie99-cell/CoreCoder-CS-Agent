import json
import os
from collections import Counter
from pathlib import Path

from corecoder.config import Config
from corecoder.cs.service import CustomerServiceSession
from corecoder.cs.trace import TraceLogger
from corecoder.llm import LLM
from corecoder.permissions import Permission
from corecoder.tools.cs import CS_TOOLS

DB = Path("data/cs/memory_day19_two_sessions.db")
DB.unlink(missing_ok=True)
TRACE = Path("logs/day19_two_sessions_trace.jsonl")
TRACE.unlink(missing_ok=True)
os.environ["CS_MEMORY_DB"] = str(DB)

cfg = Config.from_env()
llm = LLM(
    model=cfg.model,
    api_key=cfg.api_key,
    base_url=cfg.base_url,
    temperature=0.0,
    max_tokens=cfg.max_tokens,
)


def new_session(customer_id, trace=None):
    return CustomerServiceSession(
        customer_id=customer_id,
        llm=llm,
        tools=CS_TOOLS,
        permission=Permission(allow_all=True),
        memory_enabled=True,
        trace=trace,
        max_context_tokens=32000,
    )


# 第一次会话：产生一条 issue
s1 = new_session("C900", TraceLogger(TRACE, run_id="checkpoint19_s1"))
reply1 = s1.ask("我的 X1 左耳没声音，怎么办？")
facts1 = s1.store.inspect("C900")

print("=== reply1 ===")
print(reply1)
print("=== facts after session 1 ===")
for fact in facts1:
    print(fact["id"], fact["kind"], fact["key"], fact["value"], fact["provenance"])

assert facts1, "第一次会话没有写入任何记忆"
assert any(
    "X1" in fact["value"] or "左耳" in fact["value"]
    for fact in facts1
), "没有抽取到 X1/左耳问题"

# 第二次会话：同客户，新 state，同 DB
s2 = new_session("C900", TraceLogger(TRACE, run_id="checkpoint19_s2"))
block = s2.store.render_for_prompt("C900", "上次那个耳机问题")
print("=== memory block before session 2 ===")
print(block)
assert "X1" in block or "左耳" in block, "第二次会话检索不到第一次的问题"

reply2 = s2.ask("上次那个耳机问题怎么样了？")
print("=== reply2 ===")
print(reply2)
assert any(word in reply2 for word in ("X1", "左耳", "耳机")), "第二次回复没有体现记忆"
assert s2.state.memory_facts, "state.memory_facts 为空"

# 跨客户：C901 不应看到 C900 的记忆
s3 = new_session("C901")
assert s3.store.retrieve_facts("C901", "耳机", top_k=5) == [], "跨客户泄漏"
print("=== cross-customer ===")
print("C901 memory: empty")

print("=== cost ===")
print("tokens:", llm.total_prompt_tokens + llm.total_completion_tokens)
print("cost:", llm.estimated_cost)

trace_lines = [
    json.loads(line)
    for line in TRACE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
print("=== trace events ===")
print(Counter(line["event"] for line in trace_lines))
for run_id in ("checkpoint19_s1", "checkpoint19_s2"):
    events = [line["event"] for line in trace_lines if line["run_id"] == run_id]
    assert "llm_call" in events, f"{run_id} missing llm_call"
    assert "final" in events, f"{run_id} missing final"

print("=== first 5 trace lines ===")
for line in trace_lines[:5]:
    print(json.dumps(line, ensure_ascii=False))

print("checkpoint19 two sessions OK")
