"""区分 tau2 任务的“工具缺失”与“可公平打分的工具选择”。

类别：
- fair_query_only：只要求 get_order_details/get_product_details/get_item_details
  → 可公平映射到 query_order/query_product
- tool_missing_identity：需要 find_user_id_*/get_user_details
  → 我们没有客户身份查询工具，失败不能算模型选错
- tool_missing_action：需要 exchange/return/modify/cancel/transfer
  → 我们没有这些动作工具，失败不能算模型选错
- mixed：以上混合

输出：
  public_data/manifests/public_tool_mapping_quality.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


QUERY = {"get_order_details", "get_product_details", "get_item_details"}
IDENTITY = {"find_user_id_by_name_zip", "find_user_id_by_email", "get_user_details"}
ACTION = {
    "exchange_delivered_order_items",
    "return_delivered_order_items",
    "modify_pending_order_items",
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_user_address",
    "modify_pending_order_payment",
    "transfer_to_human_agents",
}
CALC = {"calculate"}


def classify(tools: set[str]) -> str:
    has_query = bool(tools & QUERY)
    has_identity = bool(tools & IDENTITY)
    has_action = bool(tools & ACTION)
    has_calc = bool(tools & CALC)

    if tools and tools <= QUERY:
        return "fair_query_only"
    if has_identity and not has_query and not has_action:
        return "tool_missing_identity"
    if has_action and not has_query and not has_identity:
        return "tool_missing_action"
    if has_calc and not (has_query or has_identity or has_action):
        return "tool_missing_calculate"
    if has_identity and (has_query or has_action):
        return "mixed_identity_missing"
    if has_action and has_query:
        return "mixed_action_missing"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        default="evals/public_suite/scenarios_public_tool.jsonl",
    )
    ap.add_argument(
        "--out",
        default="public_data/manifests/public_tool_mapping_quality.json",
    )
    args = ap.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.suite).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    counts = Counter()
    details = []
    for row in rows:
        tools = {str(t) for t in (row.get("expected_tools") or [])}
        category = classify(tools)
        counts[category] += 1
        details.append(
            {
                "id": row.get("id"),
                "split": row.get("split"),
                "expected_tools": sorted(tools),
                "mapping_class": category,
            }
        )

    fair = counts.get("fair_query_only", 0)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": args.suite,
        "total": len(rows),
        "counts": dict(counts),
        "fair_count": fair,
        "tool_missing_count": len(rows) - fair,
        "conclusion": (
            "No tau2 task is fully representable by the 4 CS tools; "
            "use Chinese public-dev CS scenarios for fair tool-selection evaluation."
        )
        if fair == 0
        else "Some tasks are fair; score only fair_query_only.",
        "details": details,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("total", "counts", "fair_count", "tool_missing_count", "conclusion")}, ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
