"""Day25: 按意图加载 Skill。默认关闭，不改变原行为。

启用：CS_SKILLS=on
目录：corecoder/cs/skills/*/SKILL.md
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent


def _parse_front_matter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) != 3:
        return {}, text
    meta = {}
    for line in parts[1].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, parts[2].lstrip("\n")


@dataclass
class Skill:
    name: str
    triggers: list[str] = field(default_factory=list)
    allowed_tools: list[str] = field(default_factory=list)
    body: str = ""
    path: str = ""

    def matches(self, text: str) -> bool:
        return any(trigger and trigger in (text or "") for trigger in self.triggers)

    def render(self) -> str:
        return f"[SKILL {self.name}]\n{self.body.strip()}"


def load_skills(directory: str | Path = DEFAULT_DIR) -> list[Skill]:
    skills = []
    for path in sorted(Path(directory).glob("*/SKILL.md")):
        meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
        name = meta.get("name") or path.parent.name
        triggers = [x.strip() for x in (meta.get("triggers") or "").split(",") if x.strip()]
        tools = [x.strip() for x in (meta.get("allowed_tools") or "").split(",") if x.strip()]
        skills.append(
            Skill(
                name=name,
                triggers=triggers,
                allowed_tools=tools,
                body=body,
                path=str(path),
            )
        )
    return skills


class SkillRegistry:
    def __init__(self, directory: str | Path = DEFAULT_DIR, enabled: bool | None = None):
        if enabled is None:
            enabled = os.getenv("CS_SKILLS", "off").strip().lower() in (
                "on",
                "1",
                "true",
                "yes",
            )
        self.enabled = enabled
        self.skills = load_skills(directory) if enabled else []

    def match(self, text: str) -> list[Skill]:
        return [skill for skill in self.skills if skill.matches(text)]

    def render(self, text: str) -> str:
        if not self.enabled:
            return ""
        return "\n\n".join(skill.render() for skill in self.match(text))
