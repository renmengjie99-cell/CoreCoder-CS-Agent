"""Day25: ChannelAdapter + MockChannel。

Agent 只认识 Message；CLI/Web/真实渠道通过 adapter 接进来。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Message:
    user_id: str
    text: str
    message_id: str = ""
    session_id: str = ""


class ChannelAdapter(Protocol):
    async def receive(self) -> Message | None: ...

    async def send_text(self, user_id: str, text: str) -> None: ...

    async def send_goods_card(self, user_id: str, goods_id: str) -> None: ...

    async def transfer_to_human(self, user_id: str, reason: str) -> bool: ...


class MockChannel:
    """从内存消息列表读入，把回复写到 outbox。"""

    def __init__(self, messages: list[Message], session_factory):
        self.messages = list(messages)
        self.session_factory = session_factory
        self.outbox: list[dict] = []

    async def receive(self) -> Message | None:
        if not self.messages:
            return None
        return self.messages.pop(0)

    async def send_text(self, user_id: str, text: str) -> None:
        self.outbox.append({"type": "text", "user_id": user_id, "text": text})

    async def send_goods_card(self, user_id: str, goods_id: str) -> None:
        self.outbox.append({"type": "goods_card", "user_id": user_id, "goods_id": goods_id})

    async def transfer_to_human(self, user_id: str, reason: str) -> bool:
        self.outbox.append({"type": "transfer", "user_id": user_id, "reason": reason})
        return True

    async def run(self) -> list[dict]:
        while True:
            message = await self.receive()
            if message is None:
                break
            session = self.session_factory(message)
            reply = session.ask(message.text, message_id=message.message_id or None)
            await self.send_text(message.user_id, reply)
        return self.outbox
