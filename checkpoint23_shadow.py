"""Day 23 checkpoint：guard loader / shadow / active 基础。

不调用模型。
用法：
    python checkpoint23_shadow.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from guards.loader import GuardRegistry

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


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="day23-shadow-") as tmp:
        root = Path(tmp)
        active_dir = root / "active"
        active_dir.mkdir()
        (active_dir / "refund.yaml").write_text(
            "id: refund_keyword\n"
            "enabled: true\n"
            "action: prompt\n"
            "match_any: 退款,退钱\n"
            "message: 先查退款政策\n",
            encoding="utf-8",
        )
        (active_dir / "disabled.yaml").write_text(
            "id: disabled_guard\n"
            "enabled: false\n"
            "match_any: 退款\n",
            encoding="utf-8",
        )

        off = GuardRegistry(active_dir, mode="off", stats_path=root / "off.json")
        check("off 不加载 guard", off.guards == [])
        check("off 不触发", off.evaluate("我要退款", expected=True) == [])

        shadow = GuardRegistry(
            active_dir, mode="shadow", stats_path=root / "shadow_stats.json"
        )
        check("shadow 加载 2 条", len(shadow.guards) == 2)
        hits = shadow.evaluate("我要退款", expected=True)
        check("shadow 命中 1 条", len(hits) == 1 and hits[0]["guard_id"] == "refund_keyword")
        check("shadow applied=0", shadow.stats["applied"] == 0)
        shadow.evaluate("你好", expected=False)
        check("shadow precision=1.0", shadow.stats["precision"] == 1.0)
        check("shadow recall=1.0", shadow.stats["recall"] == 1.0)
        stats_path = shadow.write_stats()
        saved = json.loads(stats_path.read_text(encoding="utf-8"))
        check("shadow_stats 落盘", saved["mode"] == "shadow" and saved["triggered"] == 1)
        check("disabled guard 未触发", saved["by_guard"].get("disabled_guard") is None)

        active = GuardRegistry(
            active_dir, mode="active", stats_path=root / "active_stats.json"
        )
        active.evaluate("我要退钱", expected=True)
        check("active applied>0", active.stats["applied"] == 1)

    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
