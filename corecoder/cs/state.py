"""客服会话的显式运行状态。

AgentState 不替代 Agent.messages；它持有同一个列表的引用，
让 context builder、trace 和未来的 checkpoint 能看到实时会话。
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field

_CITATION_RE = re.compile(r"\[(KB#[A-Za-z0-9._-]+)\]")


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict = field(default_factory=dict)
    result: str = ""
    error: str | None = None
    ts: float = field(default_factory=time.time)


@dataclass
class Citation:
    chunk_id: str
    doc_id: str = ""
    source: str = ""
    effective_date: str = ""


@dataclass
class AgentState:
    run_id: str = field(default_factory=lambda: f"run_{uuid.uuid4().hex[:12]}")
    customer_id: str | None = None
    current_user_text: str = ""
    messages: list[dict] = field(default_factory=list)
    step: int = 0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    pending_confirmation: dict | None = None
    escalated: bool = False
    escalation_reason: str = ""
    handoff: dict | None = None
    memory_facts: list[dict] = field(default_factory=list)
    stop_reason: str | None = None

    # Day 18 上下文装配用
    summary: str = ""
    retrieval_results: list[dict] = field(default_factory=list)
    system_prompt: str = ""
    memory_block: str = ""

    def add_tool_call(
        self,
        name: str,
        arguments: dict | None = None,
        result: str = "",
        error: str | None = None,
    ):
        record = ToolCallRecord(
            name=name,
            arguments=dict(arguments or {}),
            result=result,
            error=error,
        )
        self.tool_calls.append(record)
        return record

    def add_citation(
        self,
        chunk_id: str,
        *,
        source: str = "",
        effective_date: str = "",
    ):
        chunk_id = str(chunk_id or "").strip()
        if not chunk_id:
            return None
        if not chunk_id.startswith("KB#"):
            chunk_id = f"KB#{chunk_id}"
        if any(c.chunk_id == chunk_id for c in self.citations):
            return None

        body = chunk_id[3:]
        doc_id = body.rsplit("-", 1)[0] if "-" in body else body
        citation = Citation(
            chunk_id=chunk_id,
            doc_id=doc_id,
            source=source,
            effective_date=effective_date,
        )
        self.citations.append(citation)
        return citation

    def add_citations_from_text(self, text: str) -> list[Citation]:
        added = []
        for chunk_id in _CITATION_RE.findall(text or ""):
            citation = self.add_citation(chunk_id)
            if citation is not None:
                added.append(citation)
        return added
