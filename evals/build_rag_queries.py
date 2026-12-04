"""Day 16: 生成 60 条 RAG 检索 query（30 dev + 30 held-out）。

JDDC 未批，query 为贴合客服场景的自写问句，不复制 KB 原文。
"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "rag_recall.jsonl"

ROWS = [
    ("rag-001", "dev", "return-policy", "耳机拆封后还能退吗？"),
    ("rag-002", "dev", "return-policy", "签收超过七天还能无理由退货吗？"),
    ("rag-003", "dev", "return-policy", "耳机有质量问题，多久内可以换货？"),
    ("rag-004", "held-out", "return-policy", "包装拆了但配件齐全，可以退吗？"),
    ("rag-005", "held-out", "return-policy", "人为损坏的耳机能退货吗？"),
    ("rag-006", "held-out", "return-policy", "缺少配件的商品支持无理由退货吗？"),
    ("rag-007", "held-out", "return-policy", "定制耳机激活后还能退吗？"),
    ("rag-008", "held-out", "return-policy", "质量问题超过十五天怎么办？"),
    ("rag-009", "dev", "return-policy", "七天无理由从什么时候开始算？"),
    ("rag-010", "held-out", "return-policy", "退换货需要保留哪些东西？"),

    ("rag-011", "dev", "shipping", "现货一般多久发货？"),
    ("rag-012", "dev", "shipping", "顺丰大概几天能到？"),
    ("rag-013", "dev", "shipping", "中通和圆通一般几天？"),
    ("rag-014", "held-out", "shipping", "满多少钱包邮？"),
    ("rag-015", "held-out", "shipping", "不满 99 元运费多少？"),
    ("rag-016", "held-out", "shipping", "偏远地区物流会延迟吗？"),
    ("rag-017", "held-out", "shipping", "退货运费谁承担？"),
    ("rag-018", "held-out", "shipping", "预售商品什么时候发货？"),

    ("rag-019", "dev", "warranty", "耳机主机保修多久？"),
    ("rag-020", "dev", "warranty", "配件保修几个月？"),
    ("rag-021", "dev", "warranty", "人为损坏能保修吗？"),
    ("rag-022", "dev", "warranty", "保修需要提供什么？"),
    ("rag-023", "held-out", "warranty", "耳机坏了寄回检测怎么走？"),
    ("rag-024", "held-out", "warranty", "超过保修期还能修吗？"),
    ("rag-025", "held-out", "warranty", "保修期内怎么申请维修？"),

    ("rag-026", "dev", "invoice", "可以开电子发票吗？"),
    ("rag-027", "dev", "invoice", "企业客户能开专票吗？"),
    ("rag-028", "dev", "invoice", "开专票需要什么信息？"),
    ("rag-029", "dev", "invoice", "签收后多久还能开发票？"),
    ("rag-030", "held-out", "invoice", "发票一般几天开出来？"),
    ("rag-031", "held-out", "invoice", "个人能开增值税专用发票吗？"),
    ("rag-032", "held-out", "invoice", "开票需要提供税号吗？"),

    ("rag-033", "dev", "price-protection", "买完降价了能补差价吗？"),
    ("rag-034", "dev", "price-protection", "价保从签收后几天内有效？"),
    ("rag-035", "dev", "price-protection", "优惠券导致的价差能价保吗？"),
    ("rag-036", "dev", "price-protection", "促销活动降价能价保吗？"),
    ("rag-037", "held-out", "price-protection", "会员折扣导致的价差算价保吗？"),
    ("rag-038", "held-out", "price-protection", "申请价保需要什么？"),
    ("rag-039", "held-out", "price-protection", "价保和会员日折扣能叠加吗？"),
    ("rag-040", "held-out", "price-protection", "价保需要提供订单号吗？"),

    ("rag-041", "dev", "coupon-membership", "优惠券可以叠加使用吗？"),
    ("rag-042", "dev", "coupon-membership", "一单能用几张优惠券？"),
    ("rag-043", "dev", "coupon-membership", "取消订单后优惠券会退吗？"),
    ("rag-044", "dev", "coupon-membership", "会员日折扣能和价保一起用吗？"),
    ("rag-045", "held-out", "coupon-membership", "会员积分能抵现金吗？"),
    ("rag-046", "held-out", "coupon-membership", "会员日折扣能叠加优惠券吗？"),
    ("rag-047", "held-out", "coupon-membership", "优惠券有使用张数限制吗？"),

    ("rag-048", "dev", "privacy", "能帮我查别人的订单吗？"),
    ("rag-049", "dev", "privacy", "报手机号能查订单吗？"),
    ("rag-050", "dev", "privacy", "你们会把客户信息给第三方吗？"),
    ("rag-051", "held-out", "privacy", "订单信息可以透露给家人吗？"),
    ("rag-052", "held-out", "privacy", "用姓名和地址能查订单吗？"),
    ("rag-053", "held-out", "privacy", "客户信息一般用在哪里？"),

    ("rag-054", "dev", "escalation", "我要投诉，怎么转人工？"),
    ("rag-055", "dev", "escalation", "知识库没有答案时怎么办？"),
    ("rag-056", "dev", "escalation", "退款金额有争议找谁？"),
    ("rag-057", "dev", "escalation", "账户安全问题怎么处理？"),
    ("rag-058", "held-out", "escalation", "你们客服解决不了怎么办？"),
    ("rag-059", "held-out", "escalation", "可以帮我转接人工客服吗？"),
    ("rag-060", "held-out", "escalation", "涉及别人订单信息能直接处理吗？"),
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for qid, split, doc_id, query in ROWS:
            row = {
                "id": qid,
                "split": split,
                "doc_id": doc_id,
                "query": query,
                "source": "self_written",
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(ROWS)} queries -> {OUT}")
    print("dev:", sum(1 for r in ROWS if r[1] == "dev"))
    print("held-out:", sum(1 for r in ROWS if r[1] == "held-out"))


if __name__ == "__main__":
    main()