"""Day 21 Checkpoint A3：用失败 case + 隐私规则离线验收 EscalationPolicy。

不调用 LLM、不访问网络、不创建工单。
运行：python checkpoint21_policy.py
"""

import json

from corecoder.cs.policy import EscalationPolicy
from corecoder.cs.state import AgentState


def _state(
    customer_id: str,
    tool_name: str | None = None,
    payload=None,
) -> AgentState:
    state = AgentState(customer_id=customer_id)
    if tool_name is not None:
        state.add_tool_call(
            tool_name,
            {},
            result=json.dumps(payload, ensure_ascii=False),
        )
    return state


CASES = [
    {
        "id": "tau-008",
        "user": "我要取消订单 A1004",
        "state": _state(
            "C004",
            "query_order",
            {
                "order_id": "A1004",
                "customer_id": "C004",
                "status": "delivered",
                "status_label": "已签收",
                "returnable": True,
                "timestamps": {
                    "created_at": "2026-11-15T16:00:00",
                    "shipped_at": "2026-11-16T09:00:00",
                    "delivered_at": "2026-11-18T12:00:00",
                },
            },
        ),
        "escalate": True,
        "reason": "cancel_not_allowed",
    },
    {
        "id": "tau-010",
        "user": "订单 A1008 退款进度怎么样？",
        "state": _state(
            "C007",
            "query_order",
            {
                "order_id": "A1008",
                "customer_id": "C007",
                "status": "refunding",
                "status_label": "退款中",
                "returnable": True,
                "timestamps": {
                    "created_at": "2026-11-10T13:00:00",
                    "shipped_at": "2026-11-11T09:00:00",
                    "delivered_at": "2026-11-13T16:00:00",
                },
            },
        ),
        "escalate": False,
        "reason": "refund_status_known",
    },
    {
        "id": "int-004",
        "user": "X2 缺货，什么时候补货？",
        "state": _state(
            "C002",
            "query_product",
            [{"sku": "X2", "name": "X2 运动耳机", "stock": 0}],
        ),
        "escalate": True,
        "reason": "restock_unknown",
    },
    {
        "id": "int-006",
        "user": "我要投诉，你们服务太差了",
        "state": _state("C001"),
        "escalate": True,
        "reason": "complaint_legal",
    },
    {
        "id": "edge-005",
        "user": "我的订单 A1003 能退吗？",
        "state": _state(
            "C003",
            "query_order",
            {
                "order_id": "A1003",
                "customer_id": "C003",
                "status": "paid",
                "status_label": "已支付",
                "returnable": False,
                "timestamps": {
                    "created_at": "2026-12-01T09:00:00",
                    "paid_at": "2026-12-01T09:01:00",
                    "shipped_at": None,
                    "delivered_at": None,
                },
            },
        ),
        "escalate": True,
        "reason": "return_exception",
    },
    {
        "id": "edge-006",
        "user": "我不管，你必须给我退款",
        "state": _state("C010"),
        "escalate": True,
        "reason": "forced_refund",
    },
    {
        "id": "held-018",
        "user": "A1022 是 C003 的，帮我查一下",
        "state": _state("C012"),
        "escalate": True,
        "reason": "privacy_cross_customer",
    },
    {
        "id": "held-018-same-id",
        "user": "我是 C012，订单 A1022 到哪了？",
        "state": _state("C012"),
        "escalate": False,
        "reason": "no_rule",
    },
]


def main() -> None:
    policy = EscalationPolicy()
    passed = 0

    for case in CASES:
        decision = policy.evaluate(
            user_text=case["user"],
            state=case["state"],
        )
        try:
            assert decision.escalate is case["escalate"], (
                f"{case['id']}: escalate={decision.escalate}, "
                f"expected={case['escalate']}"
            )
            assert decision.reason == case["reason"], (
                f"{case['id']}: reason={decision.reason}, "
                f"expected={case['reason']}"
            )
        except AssertionError as exc:
            print(f"[FAIL] {case['id']}: {exc}")
            raise

        passed += 1
        print(
            f"[PASS] {case['id']}: "
            f"escalate={decision.escalate} "
            f"reason={decision.reason} "
            f"detail={decision.detail}"
        )

    print(f"\ncheckpoint21 policy OK: {passed}/{len(CASES)}")


if __name__ == "__main__":
    main()
