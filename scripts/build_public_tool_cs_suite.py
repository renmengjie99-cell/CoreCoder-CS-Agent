"""Day24+: 把 tau2 tool 任务映射成 CS 工具选择 suite。

这是 lossy 映射，只用于工具选择 baseline：
- get_order_details / find_user_id_* / get_user_details -> query_order
- get_product_details / get_item_details -> query_product
- exchange/return/modify/cancel/transfer -> escalate
- calculate -> 无 CS 对应，跳过该 action

输出：
  evals/public_suite/scenarios_public_tool_cs.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


TOOL_MAP = {
    "get_order_details": "query_order",
    "find_user_id_by_name_zip": "query_order",
    "find_user_id_by_email": "query_order",
    "get_user_details": "query_order",
    "get_product_details": "query_product",
    "get_item_details": "query_product",
    "exchange_delivered_order_items": "escalate",
    "return_delivered_order_items": "escalate",
    "modify_pending_order_items": "escalate",
    "cancel_pending_order": "escalate",
    "modify_pending_order_address": "escalate",
    "modify_user_address": "escalate",
    "modify_pending_order_payment": "escalate",
    "transfer_to_human_agents": "escalate",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def map_row(row: dict) -> dict | None:
    mapped = []
    for action in row.get("expected_actions") or []:
        name = str(action.get("name") or "")
        target = TOOL_MAP.get(name)
        if target and target not in mapped:
            mapped.append(target)
    if not mapped:
        return None

    out = dict(row)
    out["category"] = "tool_task_cs_mapped"
    out["expected_tools_cs"] = mapped
    out["expected_tools_original"] = row.get("expected_tools") or []
    out["expected_escalation"] = "escalate" in mapped
    out["sessions"] = [[row.get("input") or ""]]
    out["customer_id"] = f"PUB-{row.get('id', 'unknown')}"
    out["max_turns"] = 1
    out["checks"] = {"tool_called": mapped}
    out["tags"] = ["public_tool", "tau2_adapted"]
    out["mapping_lossy"] = True
    out["notes"] = (
        "Lossy tau2->CS tool mapping; mock tools; tool-selection only, "
        "not full CS Agent task success."
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source",
        default="evals/public_suite/scenarios_public_tool.jsonl",
    )
    ap.add_argument(
        "--out",
        default="evals/public_suite/scenarios_public_tool_cs.jsonl",
    )
    ap.add_argument(
        "--manifest",
        default="public_data/manifests/public_tool_cs.json",
    )
    args = ap.parse_args()

    src = Path(args.source)
    rows = [
        json.loads(line)
        for line in src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mapped = [m for row in rows if (m := map_row(row)) is not None]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in mapped),
        encoding="utf-8",
    )

    counts = Counter()
    by_split = Counter()
    for row in mapped:
        counts.update(row.get("expected_tools_cs") or [])
        by_split[row.get("split")] += 1
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": str(src),
        "source_sha256": _sha(src),
        "output": str(out),
        "output_sha256": _sha(out),
        "source_count": len(rows),
        "mapped_count": len(mapped),
        "skipped_count": len(rows) - len(mapped),
        "by_split": dict(by_split),
        "expected_cs_tools": dict(counts),
        "lossy": True,
        "note": "Tool-selection mapping only; mock tools; not full CS Agent task success.",
    }
    mp = Path(args.manifest)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
