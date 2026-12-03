"""CustomerAgent：只覆盖 system prompt 和记忆注入，不改主循环。"""

from ..agent import Agent
from .prompt import cs_system_prompt


class CustomerAgent(Agent):
    def __init__(
        self,
        llm,
        tools,
        memory_block: str = "",
        rules_path=None,
        customer_id: str | None = None,
        **kwargs,
    ):
        super().__init__(llm=llm, tools=tools, **kwargs)
        self.memory_block = memory_block
        self._system = cs_system_prompt(self.tools, rules_path, customer_id)

    def set_memory(self, block: str) -> None:
        self.memory_block = block

    def _full_messages(self):
        messages = super()._full_messages()
        if self.memory_block:
            # 放在 system 之后、历史之前，每轮重新注入
            messages.insert(1, {"role": "system", "content": self.memory_block})
        return messages