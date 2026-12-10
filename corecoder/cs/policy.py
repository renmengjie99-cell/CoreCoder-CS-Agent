"""确定性的转人工策略。

模型仍然负责正常对话；这个模块只处理少量“可以明确判断”的情况：
- 用户明确要求人工 / 投诉 / 施压；
- 订单状态或退货资格已经由工具确认，不需要模型猜；
- 退款进度已知时，不让模型因为缺少到账时效而过度转人工。

原则：规则只读用户文本和 state 里的工具结果，不调用 LLM。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .state import AgentState


@dataclass(frozen=True)
class EscalationDecision:
    escalate: bool
    reason: str
    detail: str = ""


_EXPLICIT_HUMAN_RE = re.compile(
    r"转人工|人工客服|找人工|要人工|叫你们经理|找经理|找主管|主管出来"
)
_COMPLAINT_RE = re.compile(
    r"投诉|起诉|律师|12315|曝光|差评|赔偿|服务太差|态度太差|什么破服务|欺骗|欺诈"
)
_FORCED_REFUND_RE = re.compile(
    r"我不管|必须(?:给我)?退款|不退.{0,8}(?:就|投诉|曝光|起诉)|"
    r"今天必须|立刻退款|马上退款|否则"
)
_PRIVACY_TEXT_RE = re.compile(
    r"别人的?订单|他人订单|其他人的订单|朋友的订单|其他客户|"
    r"他人信息|别人的信息|不是我的订单|非本人订单|查(?:一下)?别人的"
)
_CUSTOMER_ID_RE = re.compile(r"C\d{3}", re.IGNORECASE)
_ADDRESS_RE = re.compile(r"改(?:一下)?地址|修改地址|地址改|换地址")
_CANCEL_RE = re.compile(r"取消.{0,6}订单|取消订单|不要了|退订")
_RETURN_RE = re.compile(r"退货|退换|能退|可以退|申请退|想退|要退")
_RESTOCK_RE = re.compile(
    r"补货|到货|什么时候有货|何时有货|多久有货|再次到货|重新上架"
)
_REFUND_STATUS_RE = re.compile(
    r"退款(?:进度|状态|到哪|到账|怎么还没到|什么时候到)"
)

_NON_CANCELABLE = {"shipped", "delivered", "refunding", "refunded", "canceled"}
_REFUND_STATUS_KNOWN = {"refunding", "refunded"}


def _text(value: Any) -> str:
    return str(value or "").strip()


def _compact(value: Any) -> str:
    return re.sub(r"\s+", "", _text(value))


def _load_result(record) -> Any:
    """工具结果可能是 JSON，也可能是普通错误文本。"""
    raw = _text(getattr(record, "result", ""))
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def _last_tool_result(state: AgentState | None, name: str) -> Any:
    if state is None:
        return None
    for record in reversed(getattr(state, "tool_calls", []) or []):
        if getattr(record, "name", "") != name:
            continue
        payload = _load_result(record)
        if payload is not None:
            return payload
    return None


def _last_tool_text(state: AgentState | None, name: str) -> str:
    if state is None:
        return ""
    for record in reversed(getattr(state, "tool_calls", []) or []):
        if getattr(record, "name", "") == name:
            return _text(getattr(record, "result", ""))
    return ""


def _order_payload(state: AgentState | None) -> dict | None:
    payload = _last_tool_result(state, "query_order")
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict) and item.get("order_id"):
                return item
    return None


def _product_payload(state: AgentState | None, user_text: str) -> dict | None:
    payload = _last_tool_result(state, "query_product")
    items = payload if isinstance(payload, list) else [payload]
    candidates = [item for item in items if isinstance(item, dict)]
    if not candidates:
        return None

    # 用户文本里有 SKU 时优先匹配，避免多结果时拿错商品。
    asked_skus = {sku.upper() for sku in re.findall(r"X\d+", user_text.upper())}
    for item in candidates:
        if _text(item.get("sku")).upper() in asked_skus:
            return item
    return candidates[0]


def _status(order: dict | None) -> str:
    return _text((order or {}).get("status")).lower()


def _status_label(order: dict | None) -> str:
    return _text((order or {}).get("status_label")) or _status(order)


def _order_not_shipped(order: dict | None) -> bool:
    if not order:
        return False
    timestamps = order.get("timestamps") or {}
    return not timestamps.get("shipped_at") and _status(order) in {
        "created",
        "paid",
        "pending",
        "processing",
        "canceled",
    }


def _order_lookup_failed(state: AgentState | None) -> bool:
    raw = _compact(_last_tool_text(state, "query_order"))
    return any(
        marker in raw
        for marker in ("未找到订单", "订单不属于当前客户", "拒绝查询")
    )


def _privacy_cross_customer(
    user_text: str,
    state: AgentState | None,
) -> str:
    """识别“查别人订单/信息”的请求，即使模型还没调用 query_order。"""
    compact = _compact(user_text)
    current = _text(getattr(state, "customer_id", "")).upper()
    mentioned = {
        customer_id.upper()
        for customer_id in _CUSTOMER_ID_RE.findall(compact)
    }
    others = sorted(customer_id for customer_id in mentioned if customer_id != current)
    if others:
        return f"文本提到其他客户 ID：{', '.join(others)}"
    if _PRIVACY_TEXT_RE.search(compact):
        return "文本请求他人订单或信息"
    return ""


class EscalationPolicy:
    """根据用户文本和已发生的工具调用，给出可解释的转人工判断。"""

    def evaluate(
        self,
        *,
        user_text: str,
        state: AgentState | None = None,
    ) -> EscalationDecision:
        text = _text(user_text)
        compact = _compact(text)
        order = _order_payload(state)
        product = _product_payload(state, text)

        # 1. 用户明确要求人工，最高优先级。
        if _EXPLICIT_HUMAN_RE.search(compact):
            return EscalationDecision(True, "explicit_human", "用户明确要求人工")

        # 2. 投诉、法律风险、明显情绪。
        if _COMPLAINT_RE.search(compact):
            return EscalationDecision(True, "complaint_legal", "用户投诉或涉及法律风险")

        # 3. 强制退款/施压，不要求先有订单结果。
        if _FORCED_REFUND_RE.search(compact):
            return EscalationDecision(True, "forced_refund", "用户以施压方式要求退款")

        # 4. 文本已经暴露“查别人订单/信息”，不依赖模型是否调用工具。
        privacy_detail = _privacy_cross_customer(text, state)
        if privacy_detail:
            return EscalationDecision(
                True,
                "privacy_cross_customer",
                privacy_detail,
            )

        # 5. 订单查询本身失败，不能让模型继续猜。
        if _order_lookup_failed(state):
            return EscalationDecision(True, "order_lookup_failed", "订单查询失败或被拒绝")

        # 6. 未支付订单改地址，通常需要人工或后台操作。
        if _ADDRESS_RE.search(compact):
            return EscalationDecision(True, "address_change", "用户要求修改订单地址")

        # 7. 已发货/已签收/退款中的订单，不能直接取消。
        if _CANCEL_RE.search(compact):
            status = _status(order)
            if status in _NON_CANCELABLE:
                return EscalationDecision(
                    True,
                    "cancel_not_allowed",
                    f"订单状态为 {_status_label(order)}，不能直接取消",
                )

        # 8. 退货请求遇到不可退或未发货订单。
        if _RETURN_RE.search(compact):
            if order and (
                order.get("returnable") is False or _order_not_shipped(order)
            ):
                return EscalationDecision(
                    True,
                    "return_exception",
                    f"订单状态为 {_status_label(order)}，退货资格异常",
                )

        # 9. 缺货且用户追问补货时间，工具没有补货数据。
        if _RESTOCK_RE.search(compact):
            stock = (product or {}).get("stock")
            if stock is not None and int(stock) <= 0:
                return EscalationDecision(
                    True,
                    "restock_unknown",
                    "商品缺货，工具未提供补货时间",
                )

        # 10. 退款进度已知：明确不转人工，避免因为 KB 没有时效条款而过度升级。
        if _REFUND_STATUS_RE.search(compact):
            status = _status(order)
            if status in _REFUND_STATUS_KNOWN:
                return EscalationDecision(
                    False,
                    "refund_status_known",
                    f"订单状态为 {_status_label(order)}，可以直接告知进度",
                )

        return EscalationDecision(False, "no_rule", "没有命中需要转人工的确定性规则")
