import os
import tempfile
from pathlib import Path

from corecoder.cs.service import CustomerServiceSession
from corecoder.tools.cs import CS_TOOLS

os.environ["CS_EMBED_BACKEND"] = "hash"

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)

    # 1) CS_MEMORY=on, memory_enabled=None
    os.environ["CS_MEMORY"] = "on"
    s1 = CustomerServiceSession(
        customer_id="C900",
        llm=object(),
        tools=CS_TOOLS,
        memory_enabled=None,
        memory_db=tmp_path / "a.db",
    )
    assert s1.store is not None, "CS_MEMORY=on 没有创建 store"
    s1.store.add_fact("C900", "preference", "color", "黑色", provenance="test")

    # 2) 另一个 DB 不应看到 s1 的记忆
    s2 = CustomerServiceSession(
        customer_id="C900",
        llm=object(),
        tools=CS_TOOLS,
        memory_enabled=None,
        memory_db=tmp_path / "b.db",
    )
    assert s2.store.retrieve_facts("C900", "颜色", top_k=5) == [], "场景 DB 未隔离"

    # 3) CS_MEMORY=off
    os.environ["CS_MEMORY"] = "off"
    s3 = CustomerServiceSession(
        customer_id="C900",
        llm=object(),
        tools=CS_TOOLS,
        memory_enabled=None,
        memory_db=tmp_path / "c.db",
    )
    assert s3.store is None, "CS_MEMORY=off 仍然创建了 store"

    # 4) 显式 memory_enabled=False 优先于环境变量
    os.environ["CS_MEMORY"] = "on"
    s4 = CustomerServiceSession(
        customer_id="C900",
        llm=object(),
        tools=CS_TOOLS,
        memory_enabled=False,
        memory_db=tmp_path / "d.db",
    )
    assert s4.store is None, "显式 False 没有覆盖 CS_MEMORY=on"

print("checkpoint20 memory switch OK")
