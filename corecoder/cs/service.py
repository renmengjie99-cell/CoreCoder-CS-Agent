"""一次客服会话的编排：取记忆 → chat → 写回记忆。"""

from .agent import CustomerAgent


class CustomerServiceSession:
    def __init__(
        self,
        customer_id,
        llm,
        tools,
        permission=None,
        memory_enabled=False,
        rules_path=None,
        max_context_tokens=32000,
    ):
        self.customer_id = customer_id
        self.memory_enabled = memory_enabled
        self.store = None

        if memory_enabled:
            # Day 18 之后才有 memory.store；今天默认关闭。
            try:
                from ..memory.store import MemoryStore
            except ImportError as exc:
                raise RuntimeError("记忆模块尚未实现，Day 18 之后才能开启") from exc
            self.store = MemoryStore()

        self.agent = CustomerAgent(
            llm=llm,
            tools=tools,
            permission=permission,
            customer_id=customer_id,
            rules_path=rules_path,
            max_context_tokens=max_context_tokens,
        )

    def ask(self, text: str, on_tool=None) -> str:
        if self.store is not None:
            self.agent.set_memory(
                self.store.render_for_prompt(self.customer_id, text)
            )

        reply = self.agent.chat(text, on_tool=on_tool)

        if self.store is not None:
            self.store.observe(self.customer_id, text, reply, self.agent.llm)

        return reply