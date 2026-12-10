import os
from pathlib import Path

from corecoder.config import Config
from corecoder.cs.service import CustomerServiceSession
from corecoder.llm import LLM
from corecoder.memory.extract import extract_facts
from corecoder.permissions import Permission
from corecoder.tools.cs import CS_TOOLS

DB = Path("data/cs/memory_mem009_debug.db")
DB.unlink(missing_ok=True)

cfg = Config.from_env()
llm = LLM(
    model=cfg.model,
    api_key=cfg.api_key,
    base_url=cfg.base_url,
    temperature=0.0,
    max_tokens=cfg.max_tokens,
)

first = "你们之前承诺 48 小时内回复我，现在还没消息"
second = "客服之前承诺多久回复？"

s1 = CustomerServiceSession(
    customer_id="C905",
    llm=llm,
    tools=CS_TOOLS,
    permission=Permission(allow_all=True),
    memory_enabled=True,
    memory_db=DB,
)
reply1 = s1.ask(first)
print("=== reply1 ===")
print(reply1)
print("=== extracted raw ===")
print(extract_facts(llm, first, reply1, source_turn="debug:turn_1"))
print("=== stored facts ===")
for fact in s1.store.inspect("C905"):
    print(fact)
print("=== rendered query ===")
print(s1.store.render_for_prompt("C905", second, top_k=5))

s2 = CustomerServiceSession(
    customer_id="C905",
    llm=llm,
    tools=CS_TOOLS,
    permission=Permission(allow_all=True),
    memory_enabled=True,
    memory_db=DB,
)
print("=== memory block before session 2 ===")
print(s2.store.render_for_prompt("C905", second, top_k=5))
reply2 = s2.ask(second)
print("=== retrieved facts after ask ===")
for fact in s2.state.memory_facts:
    print(fact)
print("=== reply2 ===")
print(reply2)
