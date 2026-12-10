from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from corecoder.memory.extract import extract_facts
from corecoder.memory.store import MemoryStore
from corecoder.rag.embed import HashEmbedder


class FakeLLM:
    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        return SimpleNamespace(
            content="""
            [
              {"kind": "issue", "key": "x1_fault", "value": "X1 左耳没声音",
               "source_turn": "user", "confidence": 0.9, "expires_at": null}
            ]
            """
        )


class BadLLM:
    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        return SimpleNamespace(content="这不是 JSON")


class OrderLLM:
    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        return SimpleNamespace(
            content='[{"kind": "order_state", "key": "order", "value": "已发货", "confidence": 0.9}]'
        )


class LowConfLLM:
    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        return SimpleNamespace(
            content='[{"kind": "preference", "key": "color", "value": "喜欢黑色", "confidence": 0.3}]'
        )


class SlashTurnLLM:
    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        return SimpleNamespace(
            content='[{"kind": "issue", "key": "x1_fault", "value": "X1 左耳没声音", '
                    '"source_turn": "user/turn_1", "confidence": 0.9}]'
        )


class StatusLLM:
    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        return SimpleNamespace(
            content='[{"kind": "issue", "key": "x1_fault", '
                    '"value": "客户反馈 X1 耳机左耳没有声音，尚未解决", '
                    '"source_turn": "user", "confidence": 0.9}]'
        )


class TicketCommitmentLLM:
    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        return SimpleNamespace(
            content='[{"kind": "commitment", "key": "ticket", '
                    '"value": "已创建人工工单Te9a6554f，人工客服会尽快联系", '
                    '"source_turn": "assistant", "confidence": 0.9}]'
        )


facts = extract_facts(FakeLLM(), "X1 左耳没声音", "我帮你转保修", source_turn="s1:t1")
assert len(facts) == 1
assert facts[0]["kind"] == "issue"
assert facts[0]["value"] == "X1 左耳没声音"
assert facts[0]["source_turn"] == "s1:t1:user"

slash_facts = extract_facts(SlashTurnLLM(), "X1 左耳没声音", "我帮你转保修", source_turn="s1:t1")
assert slash_facts[0]["source_turn"] == "s1:t1:user"

status_facts = extract_facts(StatusLLM(), "X1 左耳没声音", "我帮你转保修", source_turn="s1:t1")
assert status_facts[0]["value"] == "客户反馈 X1 耳机左耳没有声音"

ticket_facts = extract_facts(TicketCommitmentLLM(), "承诺没兑现", "已创建工单", source_turn="s1:t1")
assert ticket_facts == []

assert extract_facts(BadLLM(), "hello", "hi") == []
assert extract_facts(OrderLLM(), "订单发货了吗", "已发货") == []
assert extract_facts(LowConfLLM(), "我喜欢黑色", "好的") == []

with TemporaryDirectory() as tmp:
    store = MemoryStore(Path(tmp) / "memory.db", embedder=HashEmbedder())
    ids = store.observe(
        "C900",
        "X1 左耳没声音",
        "我帮你转保修",
        FakeLLM(),
        source_turn="s1:t1",
    )
    assert len(ids) == 1
    hits = store.retrieve_facts("C900", "耳机 问题", top_k=5)
    assert any("X1" in hit["text"] for hit in hits)
    assert hits[0]["provenance"] == "s1:t1:user"

print("checkpoint19 OK")
