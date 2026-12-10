"""Day25 checkpoint：Skill 加载/匹配/关闭不变。"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from corecoder.cs.service import CustomerServiceSession
from corecoder.cs.skills.loader import SkillRegistry, load_skills
from corecoder.llm import LLMResponse
from corecoder.permissions import Permission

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


class FakeLLM:
    model = "fake"

    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        return LLMResponse(content="fake reply")


def main() -> None:
    skills = load_skills()
    check("加载 3 个 Skill", len(skills) == 3, str([s.name for s in skills]))
    names = {s.name for s in skills}
    check("Skill 名称齐全", names == {"refund", "warranty", "complaint"}, str(names))

    registry = SkillRegistry(enabled=True)
    check("退款命中 refund", [s.name for s in registry.match("我要退款")] == ["refund"])
    check("保修命中 warranty", [s.name for s in registry.match("耳机坏了还能保修吗")] == ["warranty"])
    check("投诉命中 complaint", [s.name for s in registry.match("我要投诉")] == ["complaint"])
    check("无关问题不命中", registry.match("你们几点上班") == [])

    block = registry.render("我要退款")
    check("render 含 skill 标记", "[SKILL refund]" in block and "query_order" in block)

    old = os.environ.get("CS_SKILLS")
    os.environ["CS_SKILLS"] = "off"
    try:
        off = SkillRegistry()
        check("默认关闭时不加载", off.skills == [])
        check("关闭时 render 为空", off.render("我要退款") == "")
    finally:
        if old is None:
            os.environ.pop("CS_SKILLS", None)
        else:
            os.environ["CS_SKILLS"] = old

    with tempfile.TemporaryDirectory(prefix="day25-skill-") as tmp:
        p = Path(tmp) / "x" / "SKILL.md"
        p.parent.mkdir()
        p.write_text("---\nname: x\ntriggers: 测试\n---\nbody\n", encoding="utf-8")
        check("临时目录可加载", load_skills(tmp)[0].name == "x")

    # Session 集成：开启时注入 skill block，关闭时不注入
    old = os.environ.get("CS_SKILLS")
    try:
        os.environ["CS_SKILLS"] = "on"
        session = CustomerServiceSession(
            customer_id="C001",
            llm=FakeLLM(),
            tools=[],
            permission=Permission(allow_all=True),
            memory_enabled=False,
            allow_kb=False,
            session_id="skill-on",
        )
        session.ask("我要退款")
        check("Session 注入 refund skill", "[SKILL refund]" in (session.agent.memory_block or ""), session.agent.memory_block)

        os.environ["CS_SKILLS"] = "off"
        session_off = CustomerServiceSession(
            customer_id="C001",
            llm=FakeLLM(),
            tools=[],
            permission=Permission(allow_all=True),
            memory_enabled=False,
            allow_kb=False,
            session_id="skill-off",
        )
        session_off.ask("我要退款")
        check("关闭时 Session 不注入 skill", "[SKILL" not in (session_off.agent.memory_block or ""), session_off.agent.memory_block)
    finally:
        if old is None:
            os.environ.pop("CS_SKILLS", None)
        else:
            os.environ["CS_SKILLS"] = old

    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
