"""Day 23: 工具调用审计。

原则：
- 每次工具调用都留一条线，包括被权限/策略拦截的调用；
- 默认只记 hash 和长度，不把原始参数、回复写进审计；
- 审计失败不能影响主对话（写盘异常吞掉并继续）。
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .trace import hash_payload, hash_text


class AuditLogger:
    def __init__(self, path: str | Path = "logs/audit.jsonl", run_id: str | None = None):
        self.path = Path(path)
        self.run_id = run_id
        self._lock = threading.Lock()

    def record(
        self,
        *,
        tool: str,
        customer_id: str | None = None,
        arguments: dict | None = None,
        result: str = "",
        error: str | None = None,
        permission: str = "",
        phase: str = "executed",
        guard_id: str | None = None,
        run_id: str | None = None,
    ) -> dict:
        arguments = arguments or {}
        ok = error is None and not str(result).startswith("Error")
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "epoch": round(time.time(), 3),
            "run_id": run_id or self.run_id or "",
            "who": customer_id or "",
            "tool": tool,
            "permission": permission,
            "phase": phase,
            "args_hash": hash_payload(arguments),
            "arg_keys": sorted(arguments.keys()),
            "result_hash": hash_text(str(result)) if result else "",
            "result_chars": len(str(result)),
            "ok": ok,
            "error": (error or "")[:200],
            "guard_id": guard_id or "",
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(entry, ensure_ascii=False, sort_keys=True)
            with self._lock:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except OSError:
            # 审计是旁路，不能因为磁盘/权限问题打断客服回复。
            pass
        return entry
