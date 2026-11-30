"""A minimal tool: say hello."""

from typing import ClassVar

from .base import Tool


class HelloTool(Tool):
    name = "hello"
    description = "Say hello to someone by name. Use this when the user asks you to greet a person."
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The person's name.",
            },
        },
        "required": ["name"],
    }

    def execute(self, name: str) -> str:
        return f"Hello, {name}!"
