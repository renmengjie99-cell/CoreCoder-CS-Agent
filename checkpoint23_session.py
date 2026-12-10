"""Day 23 / E1 checkpoint：session 串行 + message_id 幂等。

不调用真实模型。
用法：
    python checkpoint23_session.py
"""

from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from corecoder.cs.service import CustomerServiceSession
from corecoder.cs.session_guard import MessageIdempotencyStore
from corecoder.permissions import Permission
from corecoder.tools.cs import CS_TOOLS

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


class FakeResponse:
    def __init__(self, content: str):
        self.content = content
        self.tool_calls = []
        self.message = {"role": "assistant", "content": content}
        self.prompt_tokens = 1
        self.completion_tokens = 1


class FakeLLM:
    def __init__(self, delay: float = 0.0):
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.delay = delay
        self._lock = threading.Lock()

    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        with self._lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            return FakeResponse(f"reply-{self.calls}")
        finally:
            with self._lock:
                self.active -= 1


def make_session(llm, customer_id="C001", session_id="s1", store=None):
    return CustomerServiceSession(
        customer_id=customer_id,
        llm=llm,
        tools=[],
        permission=Permission(allow_all=True),
        memory_enabled=False,
        allow_kb=False,
        session_id=session_id,
        idempotency_store=store,
    )


def main() -> None:
    tools = {tool.name: tool for tool in CS_TOOLS}
    check("query_product side_effect=False", tools["query_product"].side_effect is False)
    check("query_product read_only=True", tools["query_product"].read_only is True)
    check("escalate side_effect=True", tools["escalate"].side_effect is True)
    check("escalate read_only=False", tools["escalate"].read_only is False)

    with tempfile.TemporaryDirectory(prefix="day23-session-") as tmp:
        store = MessageIdempotencyStore(Path(tmp) / "idem.db")
        llm = FakeLLM()
        session = make_session(llm, store=store)

        first = session.ask("你好", message_id="m1")
        second = session.ask("你好", message_id="m1")
        check("重复 message_id 返回同一回复", first == second)
        check("重复 message_id 不重复调模型", llm.calls == 1, f"calls={llm.calls}")
        check("幂等表写入一条", store.count() == 1, f"count={store.count()}")

        third = session.ask("换个问题", message_id="m2")
        check("新 message_id 会执行", third != first and llm.calls == 2)

    # 同一 session_id 的并发消息必须串行
    slow = FakeLLM(delay=0.05)
    sessions = [make_session(slow, session_id="same-session") for _ in range(2)]
    threads = [
        threading.Thread(target=lambda s=s: s.ask("并发消息"), daemon=True)
        for s in sessions
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    check("同一 session 最大并发=1", slow.max_active == 1, f"max_active={slow.max_active}")
    check("两个并发消息都完成", slow.calls == 2, f"calls={slow.calls}")

    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
