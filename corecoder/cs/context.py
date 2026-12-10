"""Day 18: 客服上下文分区装配。

预算：
- policy + tools 35%
- memory 10%
- summary 15%
- 最近对话 30%
- 检索结果 10%

关键约束：最近对话按尾部截断时，不能把 tool 消息和产生它的
assistant tool_calls 拆开，否则 OpenAI-compatible API 会拒绝请求。
"""

from __future__ import annotations

from ..context import ContextManager, estimate_tokens
from .state import AgentState

CONTEXT_BUDGET = {
    "policy": 0.35,
    "memory": 0.10,
    "summary": 0.15,
    "recent": 0.30,
    "retrieval": 0.10,
}


def _message_tokens(message: dict) -> int:
    return estimate_tokens([message])


def _truncate(text: str, max_tokens: int) -> str:
    if not text or max_tokens <= 0:
        return ""
    if estimate_tokens([{"role": "system", "content": text}]) <= max_tokens:
        return text
    # 粗略按 2 字符/token 截断，宁可少留一点
    limit = max(1, int(max_tokens * 2))
    return text[:limit].rstrip() + "\n...(truncated)"


def _safe_tail_start(messages: list[dict], start: int) -> int:
    """如果切在 tool 消息上，向前回退到对应的 assistant tool_calls。"""
    start = max(0, min(start, len(messages)))
    while 0 < start < len(messages) and messages[start].get("role") == "tool":
        start -= 1
    return start


def _recent_tail(messages: list[dict], max_tokens: int) -> list[dict]:
    if not messages:
        return []

    total = 0
    start = len(messages)
    for i in range(len(messages) - 1, -1, -1):
        cost = _message_tokens(messages[i])
        # 至少保留最后一条，避免预算过小时上下文为空
        if start < len(messages) and total + cost > max_tokens:
            break
        total += cost
        start = i

    start = _safe_tail_start(messages, start)
    return messages[start:]


def _render_facts(facts: list[dict]) -> str:
    lines = ["# 长期记忆（仅当前客户；格式 [KIND|PROVENANCE|日期]）"]
    for fact in facts:
        kind = str(fact.get("kind") or "fact").upper()
        provenance = str(fact.get("provenance") or "unknown").replace("\n", " ")
        date = str(fact.get("created_at") or "")[:10]
        text = " ".join(str(fact.get("text") or fact.get("value") or "").split())
        if text:
            lines.append(f"- [{kind}|{provenance}|{date}] {text}")
    return "\n".join(lines) if len(lines) > 1 else ""


def _render_retrieval(results: list[dict]) -> str:
    lines = []
    for item in results:
        chunk_id = item.get("chunk_id") or "KB#?"
        text = " ".join(str(item.get("text") or "").split())
        if text:
            lines.append(f"[{chunk_id}] {text}")
    return "\n".join(lines)


def build_cs_context(
    state: AgentState,
    *,
    system_prompt: str = "",
    memory_block: str = "",
    max_tokens: int = 32000,
) -> list[dict]:
    """按分区预算组装一轮 LLM 请求的消息列表。"""
    max_tokens = max(1, int(max_tokens))
    budgets = {name: max(1, int(max_tokens * ratio)) for name, ratio in CONTEXT_BUDGET.items()}

    system = system_prompt or state.system_prompt
    memory = memory_block or state.memory_block
    if not memory and state.memory_facts:
        memory = _render_facts(state.memory_facts)

    history = list(state.messages or [])
    summary_prefix: list[dict] = []
    if ContextManager.has_summary_prefix(history):
        summary_prefix = history[:2]
        history = history[2:]

    out: list[dict] = []

    if system:
        out.append({"role": "system", "content": _truncate(system, budgets["policy"])})

    if memory:
        out.append({"role": "system", "content": _truncate(memory, budgets["memory"])})

    if state.summary and not summary_prefix:
        out.append(
            {
                "role": "system",
                "content": _truncate("# 会话摘要\n" + state.summary, budgets["summary"]),
            }
        )

    if state.retrieval_results:
        block = _render_retrieval(state.retrieval_results)
        if block:
            out.append(
                {
                    "role": "system",
                    "content": _truncate("# 本轮检索结果\n" + block, budgets["retrieval"]),
                }
            )

    out.extend(summary_prefix)
    out.extend(_recent_tail(history, budgets["recent"]))
    return out
