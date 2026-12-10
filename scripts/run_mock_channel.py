"""Day25: MockChannel 3 个 offline demo，不调用真实模型。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corecoder.cs.service import CustomerServiceSession
from corecoder.demo import ScriptedLLM
from corecoder.llm import LLMResponse
from corecoder.permissions import Permission
from interfaces.channel import Message, MockChannel


def main() -> None:
    replies = [
        "您好，我在。请问订单号是多少？",
        "订单 A1001 已签收，退货需要满足七天无理由条件。",
        "已为您转人工核实。",
    ]
    index = {"i": 0}

    def factory(message: Message):
        idx = min(index["i"], len(replies) - 1)
        index["i"] += 1
        return CustomerServiceSession(
            customer_id=message.user_id,
            llm=ScriptedLLM([LLMResponse(content=replies[idx])]),
            tools=[],
            permission=Permission(allow_all=True),
            memory_enabled=False,
            allow_kb=False,
            session_id=message.session_id or message.user_id,
        )

    messages = [
        Message("C001", "你好", message_id="m1", session_id="s1"),
        Message("C001", "订单 A1001 能退吗？", message_id="m2", session_id="s1"),
        Message("C002", "我要转人工", message_id="m3", session_id="s2"),
    ]
    channel = MockChannel(messages, factory)
    outbox = asyncio.run(channel.run())

    assert len(outbox) == 3, outbox
    assert all(item["type"] == "text" for item in outbox), outbox
    print("PASS  MockChannel 3 个消息")
    print("PASS  3 条回复写入 outbox")
    for item in outbox:
        print(f"  {item['user_id']}: {item['text']}")


if __name__ == "__main__":
    main()
