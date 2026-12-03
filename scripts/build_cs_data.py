"""Day 11: 生成客服 mock 数据（固定 seed，可复现）。

schema 参考 τ²-bench retail；订单状态分布参考 Olist 的公开统计，
只借结构和分布，不复制原始数据。所有内容均为合成数据。
"""

import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "cs"

PRODUCTS = [
    {
        "sku": "X1",
        "name": "X1 主动降噪耳机",
        "category": "耳机",
        "price": 499,
        "stock": 12,
        "attributes": {"颜色": "黑色", "续航": "8 小时", "降噪": "40dB", "蓝牙": "5.3"},
        "description": "40dB 主动降噪，单次续航 8 小时，蓝牙 5.3。",
        "source": "synthetic",
    },
    {
        "sku": "X2",
        "name": "X2 运动耳机",
        "category": "耳机",
        "price": 299,
        "stock": 0,
        "attributes": {"颜色": "白色", "防水": "IPX5", "佩戴": "耳挂式"},
        "description": "IPX5 防水，耳挂式佩戴，适合跑步。",
        "source": "synthetic",
    },
    {
        "sku": "X3",
        "name": "X3 头戴式耳机",
        "category": "耳机",
        "price": 799,
        "stock": 5,
        "attributes": {"颜色": "深灰", "续航": "40 小时", "连接": "双设备"},
        "description": "40 小时续航，支持双设备连接。",
        "source": "synthetic",
    },
    {
        "sku": "X4",
        "name": "X4 入门有线耳机",
        "category": "耳机",
        "price": 99,
        "stock": 50,
        "attributes": {"接口": "3.5mm", "重量": "轻量"},
        "description": "3.5mm 接口，轻量入耳式。",
        "source": "synthetic",
    },
    {
        "sku": "X5",
        "name": "X5 会议耳机",
        "category": "耳机",
        "price": 599,
        "stock": 3,
        "attributes": {"麦克风": "双麦克风降噪", "接口": "USB-C"},
        "description": "双麦克风降噪，USB-C 连接，适合会议。",
        "source": "synthetic",
    },
    {
        "sku": "X6",
        "name": "X6 儿童耳机",
        "category": "耳机",
        "price": 159,
        "stock": 20,
        "attributes": {"音量限制": "85dB", "材质": "环保"},
        "description": "85dB 音量限制，环保材质。",
        "source": "synthetic",
    },
    {
        "sku": "X7",
        "name": "X7 真无线耳机",
        "category": "耳机",
        "price": 399,
        "stock": 8,
        "attributes": {"降噪": "主动降噪", "充电盒": "支持"},
        "description": "真无线主动降噪，带充电盒。",
        "source": "synthetic",
    },
    {
        "sku": "X8",
        "name": "X8 骨传导耳机",
        "category": "耳机",
        "price": 699,
        "stock": 6,
        "attributes": {"防水": "IP67", "佩戴": "骨传导"},
        "description": "IP67 防水，骨传导运动耳机。",
        "source": "synthetic",
    },
    {
        "sku": "X9",
        "name": "X9 电竞耳机",
        "category": "耳机",
        "price": 899,
        "stock": 1,
        "attributes": {"延迟": "低延迟", "麦克风": "可拆卸"},
        "description": "低延迟电竞耳机，可拆卸麦克风。",
        "source": "synthetic",
    },
    {
        "sku": "X10",
        "name": "X10 便携音箱",
        "category": "音箱",
        "price": 1299,
        "stock": 25,
        "attributes": {"防水": "IPX7", "续航": "12 小时"},
        "description": "IPX7 防水便携音箱，续航 12 小时。",
        "source": "synthetic",
    },
]

ORDERS = [
    {
        "order_id": "A1001",
        "customer_id": "C001",
        "items": [{"sku": "X1", "qty": 1, "unit_price": 499}],
        "status": "delivered",
        "status_label": "已签收",
        "timestamps": {
            "created_at": "2026-11-20T10:00:00",
            "paid_at": "2026-11-20T10:05:00",
            "shipped_at": "2026-11-21T09:00:00",
            "delivered_at": "2026-11-23T15:30:00",
        },
        "logistics": "顺丰 SF123456",
        "returnable": True,
        "return_deadline": "2026-12-10",
        "source": "synthetic",
    },
    {
        "order_id": "A1002",
        "customer_id": "C002",
        "items": [{"sku": "X2", "qty": 1, "unit_price": 299}],
        "status": "shipped",
        "status_label": "运输中",
        "timestamps": {
            "created_at": "2026-11-28T14:00:00",
            "paid_at": "2026-11-28T14:02:00",
            "shipped_at": "2026-11-30T10:00:00",
            "delivered_at": None,
        },
        "logistics": "中通 ZT998877",
        "returnable": False,
        "return_deadline": None,
        "source": "synthetic",
    },
    {
        "order_id": "A1003",
        "customer_id": "C003",
        "items": [{"sku": "X3", "qty": 1, "unit_price": 799}],
        "status": "paid",
        "status_label": "已支付",
        "timestamps": {
            "created_at": "2026-12-01T09:00:00",
            "paid_at": "2026-12-01T09:01:00",
            "shipped_at": None,
            "delivered_at": None,
        },
        "logistics": "待发货",
        "returnable": False,
        "return_deadline": None,
        "source": "synthetic",
    },
    {
        "order_id": "A1004",
        "customer_id": "C004",
        "items": [{"sku": "X4", "qty": 2, "unit_price": 99}],
        "status": "delivered",
        "status_label": "已签收",
        "timestamps": {
            "created_at": "2026-11-15T16:00:00",
            "paid_at": "2026-11-15T16:02:00",
            "shipped_at": "2026-11-16T09:00:00",
            "delivered_at": "2026-11-18T12:00:00",
        },
        "logistics": "圆通 YT112233",
        "returnable": True,
        "return_deadline": "2026-12-05",
        "source": "synthetic",
    },
    {
        "order_id": "A1005",
        "customer_id": "C005",
        "items": [{"sku": "X5", "qty": 1, "unit_price": 599}],
        "status": "canceled",
        "status_label": "已取消",
        "timestamps": {
            "created_at": "2026-11-25T11:00:00",
            "paid_at": None,
            "shipped_at": None,
            "delivered_at": None,
        },
        "logistics": "未发货",
        "returnable": False,
        "return_deadline": None,
        "source": "synthetic",
    },
    {
        "order_id": "A1006",
        "customer_id": "C006",
        "items": [{"sku": "X6", "qty": 1, "unit_price": 159}],
        "status": "delivered",
        "status_label": "已签收",
        "timestamps": {
            "created_at": "2026-11-22T08:30:00",
            "paid_at": "2026-11-22T08:31:00",
            "shipped_at": "2026-11-23T10:00:00",
            "delivered_at": "2026-11-25T14:00:00",
        },
        "logistics": "韵达 YD445566",
        "returnable": True,
        "return_deadline": "2026-12-15",
        "source": "synthetic",
    },
    {
        "order_id": "A1007",
        "customer_id": "C001",
        "items": [{"sku": "X3", "qty": 1, "unit_price": 799}],
        "status": "delivered",
        "status_label": "已签收",
        "timestamps": {
            "created_at": "2026-11-18T09:00:00",
            "paid_at": "2026-11-18T09:03:00",
            "shipped_at": "2026-11-19T10:00:00",
            "delivered_at": "2026-11-21T17:00:00",
        },
        "logistics": "顺丰 SF778899",
        "returnable": True,
        "return_deadline": "2026-12-20",
        "source": "synthetic",
    },
    {
        "order_id": "A1008",
        "customer_id": "C007",
        "items": [{"sku": "X7", "qty": 1, "unit_price": 399}],
        "status": "refunding",
        "status_label": "退款中",
        "timestamps": {
            "created_at": "2026-11-10T13:00:00",
            "paid_at": "2026-11-10T13:02:00",
            "shipped_at": "2026-11-11T09:00:00",
            "delivered_at": "2026-11-13T16:00:00",
        },
        "logistics": "中通 ZT667788",
        "returnable": True,
        "return_deadline": "2026-12-17",
        "source": "synthetic",
    },
    {
        "order_id": "A1009",
        "customer_id": "C008",
        "items": [{"sku": "X8", "qty": 1, "unit_price": 699}],
        "status": "created",
        "status_label": "待支付",
        "timestamps": {
            "created_at": "2026-12-03T09:00:00",
            "paid_at": None,
            "shipped_at": None,
            "delivered_at": None,
        },
        "logistics": "待支付",
        "returnable": False,
        "return_deadline": None,
        "source": "synthetic",
    },
    {
        "order_id": "A1010",
        "customer_id": "C009",
        "items": [{"sku": "X9", "qty": 1, "unit_price": 899}],
        "status": "refunded",
        "status_label": "已退款",
        "timestamps": {
            "created_at": "2026-11-05T10:00:00",
            "paid_at": "2026-11-05T10:02:00",
            "shipped_at": "2026-11-06T09:00:00",
            "delivered_at": "2026-11-08T15:00:00",
        },
        "logistics": "顺丰 SF990011",
        "returnable": True,
        "return_deadline": "2026-12-15",
        "source": "synthetic",
    },
]


def main(seed: int = 42) -> None:
    rng = random.Random(seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "kb").mkdir(parents=True, exist_ok=True)

    products = PRODUCTS[:]
    orders = ORDERS[:]
    rng.shuffle(products)
    rng.shuffle(orders)

    (DATA_DIR / "products.json").write_text(
        json.dumps(products, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (DATA_DIR / "orders.json").write_text(
        json.dumps(orders, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    status_count = {}
    for order in orders:
        status_count[order["status"]] = status_count.get(order["status"], 0) + 1

    print(f"seed: {seed}")
    print(f"products: {len(products)} -> {DATA_DIR / 'products.json'}")
    print(f"orders: {len(orders)} -> {DATA_DIR / 'orders.json'}")
    print("status distribution:", status_count)
    print(f"kb dir: {DATA_DIR / 'kb'}（KB 文件需手工创建）")


if __name__ == "__main__":
    main()