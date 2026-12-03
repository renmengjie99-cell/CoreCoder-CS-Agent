"""Day 14: 把客服数据扩到 30 SKU / 30 订单，并修正退货截止日。

规则：
- 保留 Day 11 的 X1-X10 / A1001-A1010
- 新增 X11-X30、A1014-A1030
- 新增 A1011-A1013 三张最近签收订单，保证有“仍在 7 天内”的正例
- 所有有 delivered_at 的订单，return_deadline = delivered_at + 7 天
- 幂等：重复运行不会重复追加
"""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "cs"

STATUS_LABELS = {
    "created": "待支付",
    "paid": "已支付",
    "shipped": "运输中",
    "delivered": "已签收",
    "canceled": "已取消",
    "refunding": "退款中",
    "refunded": "已退款",
}

PRODUCT_MODELS = [
    ("降噪耳机", "主动降噪", 399, 699, {"降噪": "35dB", "蓝牙": "5.3"}),
    ("运动耳机", "IPX5 防水", 199, 399, {"防水": "IPX5", "佩戴": "耳挂式"}),
    ("头戴式耳机", "长续航", 599, 999, {"续航": "50 小时", "连接": "双设备"}),
    ("真无线耳机", "充电盒", 299, 599, {"充电盒": "支持", "降噪": "主动降噪"}),
    ("会议耳机", "双麦克风", 499, 799, {"麦克风": "双麦克风", "接口": "USB-C"}),
]


def _delivered_order(order_id, customer_id, sku, price, delivered_at, logistics):
    return {
        "order_id": order_id,
        "customer_id": customer_id,
        "items": [{"sku": sku, "qty": 1, "unit_price": price}],
        "status": "delivered",
        "status_label": "已签收",
        "timestamps": {
            "created_at": f"{delivered_at}T10:00:00",
            "paid_at": f"{delivered_at}T10:02:00",
            "shipped_at": f"{delivered_at}T18:00:00",
            "delivered_at": f"{delivered_at}T15:00:00",
        },
        "logistics": logistics,
        "returnable": True,
        "return_deadline": None,
        "source": "synthetic",
    }


def _normalize_return_deadline(order):
    delivered = order.get("timestamps", {}).get("delivered_at")
    if not delivered:
        return
    d = datetime.fromisoformat(delivered)
    order["returnable"] = True
    order["return_deadline"] = (d + timedelta(days=7)).date().isoformat()


def main(seed: int = 42) -> None:
    rng = random.Random(seed)
    products = json.loads((DATA_DIR / "products.json").read_text(encoding="utf-8"))
    orders = json.loads((DATA_DIR / "orders.json").read_text(encoding="utf-8"))

    existing_skus = {p["sku"] for p in products}
    existing_order_ids = {o["order_id"] for o in orders}

    # 1. 补到 30 个 SKU
    next_num = 11
    while len(products) < 30:
        sku = f"X{next_num}"
        next_num += 1
        if sku in existing_skus:
            continue
        name, feature, lo, hi, attrs = PRODUCT_MODELS[(len(products) - 10) % len(PRODUCT_MODELS)]
        price = rng.randrange(lo, hi + 1, 10)
        products.append(
            {
                "sku": sku,
                "name": f"{sku} {name}",
                "category": "耳机",
                "price": price,
                "stock": rng.choice([0, 1, 3, 5, 8, 12, 20, 30, 50]),
                "attributes": attrs,
                "description": f"{feature}，{sku} 系列。",
                "source": "synthetic",
            }
        )
        existing_skus.add(sku)

    price_by_sku = {p["sku"]: p["price"] for p in products}

    # 2. 补三张最近签收的订单：用于“仍在 7 天内”的正例
    recent_orders = [
        _delivered_order("A1011", "C011", "X2", price_by_sku["X2"], "2026-12-01", "顺丰 SF101011"),
        _delivered_order("A1012", "C012", "X3", price_by_sku["X3"], "2026-12-02", "中通 ZT101012"),
        _delivered_order("A1013", "C013", "X6", price_by_sku["X6"], "2026-11-30", "韵达 YD101013"),
    ]
    for order in recent_orders:
        if order["order_id"] not in existing_order_ids:
            orders.append(order)
            existing_order_ids.add(order["order_id"])

    # 3. 继续补到 30 张订单
    status_pool = [
        "delivered",
        "delivered",
        "shipped",
        "paid",
        "created",
        "canceled",
        "refunding",
        "refunded",
    ]
    carriers = ["顺丰 SF", "中通 ZT", "圆通 YT", "韵达 YD", "京东 JD"]
    next_order = 1014
    while len(orders) < 30:
        order_id = f"A{next_order}"
        next_order += 1
        if order_id in existing_order_ids:
            continue
        product = rng.choice(products)
        customer_id = f"C{rng.randint(1, 20):03d}"
        status = rng.choice(status_pool)
        created = f"2026-11-{rng.randint(1, 28):02d}"
        shipped = f"2026-11-{min(28, int(created[-2:]) + 2):02d}"
        delivered = f"2026-11-{min(30, int(created[-2:]) + 4):02d}"
        timestamps = {
            "created_at": f"{created}T10:00:00",
            "paid_at": f"{created}T10:02:00" if status != "created" else None,
            "shipped_at": None,
            "delivered_at": None,
        }
        if status in {"shipped", "delivered", "refunding", "refunded"}:
            timestamps["shipped_at"] = f"{shipped}T09:00:00"
        if status in {"delivered", "refunding", "refunded"}:
            timestamps["delivered_at"] = f"{delivered}T15:00:00"

        orders.append(
            {
                "order_id": order_id,
                "customer_id": customer_id,
                "items": [{"sku": product["sku"], "qty": 1, "unit_price": product["price"]}],
                "status": status,
                "status_label": STATUS_LABELS[status],
                "timestamps": timestamps,
                "logistics": (
                    f"{rng.choice(carriers)}{rng.randint(100000, 999999)}"
                    if status not in {"created", "canceled"}
                    else ("待支付" if status == "created" else "未发货")
                ),
                "returnable": False,
                "return_deadline": None,
                "source": "synthetic",
            }
        )
        existing_order_ids.add(order_id)

    # 4. 统一修正退货截止日：签收 + 7 天
    for order in orders:
        _normalize_return_deadline(order)

    (DATA_DIR / "products.json").write_text(
        json.dumps(products, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (DATA_DIR / "orders.json").write_text(
        json.dumps(orders, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    delivered = sum(1 for o in orders if o["status"] == "delivered")
    recent = [
        o["order_id"]
        for o in orders
        if o.get("return_deadline") and o["return_deadline"] >= "2026-12-05"
    ]
    print(f"seed: {seed}")
    print(f"products: {len(products)}")
    print(f"orders: {len(orders)}（delivered {delivered}）")
    print(f"仍在退货期内的订单: {recent}")
    print(f"written to {DATA_DIR}")


if __name__ == "__main__":
    main()