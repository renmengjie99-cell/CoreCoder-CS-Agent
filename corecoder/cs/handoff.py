"""转人工交接单（HandoffPacket）。

目标：让人工客服不用重读整段对话，也不会重复问客户已经回答过的问题。
Packet 是从 AgentState 和工具结果生成的结构化快照，不包含原始 transcript。
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from .state import AgentState


REQUIRED_FIELDS = (
    "handoff_id",
    "run_id",
    "customer_id",
    "goal",
    "entities",
    "findings",
    "recommended_action",
    "escalation_reason",
    "created_at",
)

_PII_PATTERNS = (
    (re.compile(r"1[3-9]\d{9}"), "[手机号已脱敏]"),
    (re.compile(r"\b\d{17}[\dXx]\b"), "[身份证已脱敏]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[邮箱已脱敏]"),
)
_TICKET_RE = re.compile(r"T[0-9a-f]{8}")
_SKU_RE = re.compile(r"X\d+")


def redact_pii(text: str) -> str:
    """保留业务必需的订单号；手机号、身份证、邮箱做脱敏。"""
    value = str(text or "")
    for pattern, replacement in _PII_PATTERNS:
        value = pattern.sub(replacement, value)
    return value


def _safe_text(value: Any, limit: int = 300) -> str:
    text = redact_pii(str(value or "")).strip()
    if len(text) > limit:
        return text[:limit].rstrip() + "…"
    return text


def _load_result(record) -> Any:
    raw = getattr(record, "result", "")
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(str(raw or ""))
    except (TypeError, ValueError):
        return None


def _records(state: AgentState, name: str | None = None):
    for record in getattr(state, "tool_calls", []) or []:
        if name is None or getattr(record, "name", "") == name:
            yield record


def _entities(state: AgentState) -> dict[str, Any]:
    entities: dict[str, Any] = {}

    for record in _records(state, "query_order"):
        arguments = getattr(record, "arguments", {}) or {}
        order_id = _safe_text(arguments.get("order_id"), 80)
        payload = _load_result(record)
        if isinstance(payload, dict):
            order_id = _safe_text(payload.get("order_id") or order_id, 80)
        if order_id:
            entities["order_id"] = order_id

    skus: list[str] = []
    for record in _records(state, "query_product"):
        arguments = getattr(record, "arguments", {}) or {}
        query = _safe_text(arguments.get("query"), 80)
        if _SKU_RE.fullmatch(query.upper()):
            skus.append(query.upper())

        payload = _load_result(record)
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if not isinstance(item, dict):
                continue
            sku = _safe_text(item.get("sku"), 40).upper()
            if sku and sku not in skus:
                skus.append(sku)

    if skus:
        entities["sku"] = skus[0]
        if len(skus) > 1:
            entities["skus"] = skus[:5]

    return entities


def _findings(state: AgentState) -> list[str]:
    findings: list[str] = []

    for record in _records(state, "query_order"):
        payload = _load_result(record)
        if not isinstance(payload, dict):
            continue
        order_id = _safe_text(payload.get("order_id"), 80)
        status = _safe_text(payload.get("status_label") or payload.get("status"), 80)
        if order_id or status:
            findings.append(f"订单 {order_id or '未知'} 状态：{status or '未知'}")
        if "returnable" in payload:
            findings.append(
                f"订单 {order_id or '未知'} 可退换："
                f"{'是' if payload.get('returnable') else '否'}"
            )
        logistics = _safe_text(payload.get("logistics"), 100)
        if logistics:
            findings.append(f"订单 {order_id or '未知'} 物流：{logistics}")

    for record in _records(state, "query_product"):
        payload = _load_result(record)
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if not isinstance(item, dict):
                continue
            sku = _safe_text(item.get("sku"), 40)
            if not sku:
                continue
            stock = item.get("stock")
            price = item.get("price")
            parts = [f"商品 {sku}"]
            if stock is not None:
                parts.append(f"库存 {stock}")
            if price is not None:
                parts.append(f"价格 {price}")
            findings.append("，".join(parts))

    # 同一轮重复查询可能产生重复事实，去重并限制交接单长度。
    unique = list(dict.fromkeys(findings))
    return unique[:10]


def _promises(state: AgentState) -> list[str]:
    promises: list[str] = []
    for fact in getattr(state, "memory_facts", []) or []:
        if not isinstance(fact, dict):
            continue
        if fact.get("kind") != "commitment":
            continue
        value = _safe_text(fact.get("value") or fact.get("text"), 200)
        if value and value not in promises:
            promises.append(value)
    return promises[:5]


def _citations(state: AgentState) -> list[str]:
    citations: list[str] = []
    for citation in getattr(state, "citations", []) or []:
        chunk_id = _safe_text(getattr(citation, "chunk_id", ""), 120)
        if chunk_id and chunk_id not in citations:
            citations.append(chunk_id)
    return citations[:10]


def _todos(state: AgentState, entities: dict, findings: list[str], goal: str) -> list[str]:
    todos: list[str] = []
    if not entities.get("order_id") and "订单" in goal:
        todos.append("确认订单号")
    if not findings:
        todos.append("人工核实客户问题与可用信息")
    if state.stop_reason in {
        "max_steps",
        "max_tool_calls",
        "repeated_tool_call",
    }:
        todos.append("人工接手，避免继续重复查询")
    if not todos:
        todos.append("人工接手并回复客户")
    return todos[:5]


def _recommended_action(reason: str) -> str:
    actions = {
        "cancel_not_allowed": "人工核实订单是否可取消，并告知客户处理方案",
        "return_exception": "人工核实发货与退货资格，并给出退货方案",
        "restock_unknown": "人工确认补货时间或提供替代商品",
        "complaint_legal": "人工安抚客户并记录投诉，必要时升级处理",
        "forced_refund": "人工核实退款诉求并给出处理方案",
        "address_change": "人工确认订单地址修改是否可操作",
        "order_lookup_failed": "人工核实订单号或订单归属",
        "privacy": "人工核实跨客户信息访问请求并按隐私规则处理",
        "privacy_cross_customer": "人工核实跨客户信息访问请求并按隐私规则处理",
        "max_steps": "人工接手，核实客户问题并避免自动循环",
        "max_tool_calls": "人工接手，核实客户问题并避免重复查询",
        "repeated_tool_call": "人工接手，确认客户问题是否已变化",
    }
    return actions.get(reason, "人工接手并核实客户诉求")


def _ticket_id(state: AgentState, ticket_id: str = "") -> str:
    if ticket_id:
        return _safe_text(ticket_id, 80)
    for record in reversed(list(_records(state, "escalate"))):
        match = _TICKET_RE.search(str(getattr(record, "result", "") or ""))
        if match:
            return match.group(0)
    return ""


def _goal(state: AgentState, user_text: str | None) -> str:
    value = user_text if user_text is not None else state.current_user_text
    return _safe_text(value, 300) or "客户请求人工处理"


@dataclass(frozen=True)
class HandoffPacket:
    handoff_id: str
    run_id: str
    customer_id: str
    goal: str
    entities: dict[str, Any] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)
    promises: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    todos: list[str] = field(default_factory=list)
    recommended_action: str = ""
    escalation_reason: str = ""
    ticket_id: str = ""
    created_at: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def missing_required(self) -> list[str]:
        missing = []
        data = self.to_dict()
        for name in REQUIRED_FIELDS:
            value = data.get(name)
            # 空数组/空对象是允许的：例如投诉类没有订单实体。
            if value is None or value == "":
                missing.append(name)
        return missing

    @property
    def complete(self) -> bool:
        return not self.missing_required()


def build_handoff_packet(
    state: AgentState,
    *,
    reason: str = "",
    ticket_id: str = "",
    user_text: str | None = None,
) -> HandoffPacket:
    """从当前 state 生成不可变交接单；不读取原始 messages/transcript。"""
    escalation_reason = _safe_text(
        reason or state.escalation_reason or "manual_escalation",
        120,
    )
    goal = _goal(state, user_text)
    entities = _entities(state)
    findings = _findings(state)

    return HandoffPacket(
        handoff_id=f"ho-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:8]}",
        run_id=_safe_text(state.run_id, 80),
        customer_id=_safe_text(state.customer_id, 80),
        goal=goal,
        entities=entities,
        findings=findings,
        promises=_promises(state),
        citations=_citations(state),
        todos=_todos(state, entities, findings, goal),
        recommended_action=_recommended_action(escalation_reason),
        escalation_reason=escalation_reason,
        ticket_id=_ticket_id(state, ticket_id),
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
    )
