import json
from pathlib import Path
from types import SimpleNamespace

from corecoder.cs.trace import TraceLogger, TracingLLM


class FakeLLM:
    model = "fake-model"

    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        return SimpleNamespace(
            content="ok",
            prompt_tokens=10,
            completion_tokens=2,
            tool_calls=[],
        )


path = Path("logs/checkpoint19_trace.jsonl")
path.unlink(missing_ok=True)

trace = TraceLogger(path, run_id="run_test")
llm = TracingLLM(FakeLLM(), trace)
response = llm.chat([{"role": "user", "content": "hello secret"}])

assert response.content == "ok"
assert llm.model == "fake-model"

lines = path.read_text(encoding="utf-8").splitlines()
assert len(lines) == 1

record = json.loads(lines[0])
assert record["run_id"] == "run_test"
assert record["event"] == "llm_call"
assert record["model"] == "fake-model"
assert record["prompt_tokens"] == 10
assert record["completion_tokens"] == 2
assert len(record["messages_hash"]) == 16
assert "hello secret" not in lines[0]

trace.emit(
    "tool_call",
    tool="search_kb",
    args_hash="abc123",
    arg_keys=["query", "top_k"],
    api_key="should-not-appear",
    phone="13800000000",
    nested={"email": "a@example.com", "safe": "ok"},
)

lines = path.read_text(encoding="utf-8").splitlines()
tool_record = json.loads(lines[-1])
assert tool_record["event"] == "tool_call"
assert tool_record["api_key"] == "***"
assert tool_record["phone"] == "***"
assert tool_record["nested"]["email"] == "***"
assert "should-not-appear" not in lines[-1]
assert "13800000000" not in lines[-1]

print("checkpoint19 trace logger OK")
