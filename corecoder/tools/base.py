"""Base class for all tools."""

import threading
from abc import ABC, abstractmethod

# File-mutating tools (write_file/edit_file) serialize on this, so a parallel
# batch can't interleave read-modify-write on the same file and lose an edit.
FILE_MUTATION_LOCK = threading.Lock()


class Tool(ABC):
    """Minimal tool interface. Subclass this to add new capabilities."""

    name: str
    description: str
    parameters: dict  # JSON Schema for the function args

    # Day 23：结构化的工具风险等级，权限判断不靠工具名硬编码。
    # read      = 只读查询
    # write     = 会写业务状态（工单、备注等）
    # dangerous = 资金/删除/不可逆操作
    permission_level: str = ""  # 空=未声明，交给 Permission 的名字白名单判断
    requires_confirmation: bool = False

    # Day 23 / E2：执行器元数据（执行器本身在 Day25）
    side_effect: bool = True     # 默认保守：有副作用，不能并发
    read_only: bool = False      # True 才允许只读并发
    timeout_s: float = 30.0

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Run the tool and return a text result."""
        ...

    def schema(self) -> dict:
        """OpenAI function-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
