"""Day 19: 结构化 trace 日志。

原则：
- 只记事件和 hash，不记原始消息/回复/参数值；
- 敏感字段名统一脱敏；
- 每次 run 至少能追到 llm_call / tool_call / escalation / final。
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

_SENSITIVE_KEYS = {
    "api_key",
    "authorization",
    "password",
    "secret",
    "access_token",
    "refresh_token",
    "phone",
    "phone_number",
    "email",
    "address",
    "id_card",
}


def hash_text(text: str, length: int = 16) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:length]


def hash_payload(payload, length: int = 16) -> str:
    try:
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        text = str(payload)
    return hash_text(text, length=length)


def _redact(value):
    if isinstance(value, dict):
        out = {}
        for key, child in value.items():
            if str(key).lower() in _SENSITIVE_KEYS:
                out[key] = "***"
            else:
                out[key] = _redact(child)
        return out
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


class TraceLogger:
    def __init__(self, path: str | Path = "logs/trace.jsonl", run_id: str | None = None):
        self.path = Path(path)
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields) -> dict:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_id": self.run_id,
            "event": event,
        }
        record.update(_redact(fields))

        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return record


class TracingLLM:
    """在 LLM 调用前后记录 trace；不改变返回内容。"""

    def __init__(self, llm, trace: TraceLogger):
        self.llm = llm
        self.trace = trace

    def __getattr__(self, name):
        return getattr(self.llm, name)

    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        try:
            response = self.llm.chat(
                messages=messages,
                tools=tools,
                on_token=on_token,
                on_reasoning=on_reasoning,
            )
        except Exception as exc:  # noqa: BLE001 - 记录后继续抛给主循环
            self.trace.emit("llm_error", error=type(exc).__name__)
            raise

        self.trace.emit(
            "llm_call",
            model=getattr(self.llm, "model", ""),
            messages_hash=hash_payload(messages),
            message_count=len(messages or []),
            prompt_tokens=getattr(response, "prompt_tokens", 0),
            completion_tokens=getattr(response, "completion_tokens", 0),
            tool_calls=[tc.name for tc in (getattr(response, "tool_calls", None) or [])],
        )
        return response
