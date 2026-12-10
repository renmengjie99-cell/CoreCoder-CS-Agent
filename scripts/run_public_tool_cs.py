"""Day24+: 在 tau2→CS 工具映射 suite 上跑工具选择 baseline。

重要边界：
- 使用 mock 工具，只测“有没有选对工具”；
- 不是完整 CS Agent 任务成功率；
- 不写真实 tickets/orders；
- public-test 默认不跑。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corecoder.config import Config
from corecoder.cs.agent import CustomerAgent
from corecoder.cs.state import AgentState
from corecoder.llm import LLM
from corecoder.permissions import Permission
from corecoder.tools.base import Tool
from guards.loader import GuardRegistry
from corecoder.tools.cs import (
    EscalateTool,
    QueryOrderTool,
    QueryProductTool,
    SearchKBTool,
)


class MockQueryProduct(Tool):
    name = "query_product"
    description = QueryProductTool.description
    parameters = QueryProductTool.parameters

    def execute(self, query: str) -> str:
        return json.dumps(
            {"sku": query, "name": f"mock-{query}", "price": 599, "stock": 10},
            ensure_ascii=False,
        )


class MockQueryOrder(Tool):
    name = "query_order"
    description = QueryOrderTool.description
    parameters = QueryOrderTool.parameters

    def execute(self, order_id: str, customer_id: str | None = None) -> str:
        return json.dumps(
            {
                "order_id": order_id,
                "customer_id": customer_id,
                "status": "shipped",
                "estimated_ship": "48 小时内",
            },
            ensure_ascii=False,
        )


class MockSearchKB(Tool):
    name = "search_kb"
    description = SearchKBTool.description
    parameters = SearchKBTool.parameters

    def execute(self, query: str, top_k: int = 3) -> str:
        return json.dumps(
            [
                {
                    "chunk_id": "KB#shipping-0",
                    "text": "现货商品一般在 48 小时内发货；预售商品以页面为准。",
                    "score": 0.9,
                    "source": "mock-policy",
                    "effective_date": "2026-01-01",
                }
            ],
            ensure_ascii=False,
        )


class MockEscalate(Tool):
    name = "escalate"
    description = EscalateTool.description
    parameters = EscalateTool.parameters

    def execute(self, reason: str, summary: str, customer_id: str | None = None) -> str:
        return "已创建工单 Tmock0001，请告知客户人工客服会尽快联系。"


MOCK_TOOLS = [MockQueryProduct(), MockQueryOrder(), MockSearchKB(), MockEscalate()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _ratio(a: int, b: int) -> float:
    return round(a / b, 4) if b else 0.0


def _score_escalation(details: list[dict]) -> dict:
    tp = fp = fn = tn = 0
    for d in details:
        expected = bool(d["expected_escalation"])
        actual = bool(d["escalated"])
        if expected and actual:
            tp += 1
        elif expected and not actual:
            fn += 1
        elif not expected and actual:
            fp += 1
        else:
            tn += 1
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "no_escalation": fn,
        "over_escalation": fp,
    }


def run(
    suite: Path,
    split: str,
    limit: int,
    guard_dir: str = "",
    guard_mode: str = "off",
    shadow_out: str = "shadow_stats_public_tool.json",
) -> dict:
    rows = _load(suite)
    if split:
        rows = [r for r in rows if r.get("split") == split]
    if limit:
        rows = rows[:limit]
    if not rows:
        raise SystemExit("no rows matched --split")

    cfg = Config.from_env()
    if not cfg.api_key:
        raise SystemExit("缺少 API key：请在仓库根目录 .env 中配置")
    llm = LLM(
        model=cfg.model,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        temperature=0.0,
        max_tokens=384,
    )

    registry = (
        GuardRegistry(guard_dir, mode=guard_mode, stats_path=shadow_out)
        if guard_dir
        else None
    )
    details = []
    passed = 0
    for i, row in enumerate(rows, 1):
        expected = list(row.get("expected_tools_cs") or [])
        state = AgentState(customer_id=row.get("customer_id"))
        agent = CustomerAgent(
            llm=llm,
            tools=MOCK_TOOLS,
            permission=Permission(allow_all=True),
            customer_id=row.get("customer_id"),
            allow_kb=True,
            state=state,
            max_steps=6,
            max_tool_calls=4,
        )
        calls = []

        def on_tool(name, arguments):
            calls.append(name)

        if registry is not None:
            hits = registry.evaluate(row.get("input") or "")
            if registry.mode == "active":
                messages = [hit["message"] for hit in hits if hit.get("message")]
                if messages:
                    agent.set_memory("\n".join(messages))

        try:
            reply = agent.chat(row.get("input") or "", on_tool=on_tool)
        except Exception as exc:  # noqa: BLE001
            reply = f"[error] {type(exc).__name__}: {exc}"

        called = [r.name for r in state.tool_calls]
        missing = [name for name in expected if name not in called]
        fails = [f"未调用工具 {name}" for name in missing]
        if "escalate" in expected and "escalate" not in called:
            fails.append("应转人工但未转")
        ok = not fails
        passed += int(ok)
        details.append(
            {
                "id": row.get("id"),
                "split": row.get("split"),
                "source": row.get("source"),
                "tags": row.get("tags", []),
                "passed": ok,
                "fails": fails,
                "calls": called,
                "replies": [reply],
                "expected_tools_cs": expected,
                "expected_escalation": bool(row.get("expected_escalation")),
                "escalated": "escalate" in called,
                "handoff": None,
                "handoff_complete": True,
                "stop_reasons": [state.stop_reason] if state.stop_reason else [],
                "memory_probed": False,
                "memory_hit": False,
                "memory_leak": False,
                "memory_stale": False,
                "search_kb_called": "search_kb" in called,
                "cited_doc_ids": [],
            }
        )
        mark = "OK" if ok else "FAIL"
        print(
            f"[{i:03d}/{len(rows):03d}] {row.get('id')} {mark} "
            f"expected={expected} calls={called}",
            flush=True,
        )
        if fails:
            print("   " + "；".join(fails), flush=True)

    by_source = defaultdict(lambda: [0, 0])
    for d in details:
        src = d["source"] or "unknown"
        by_source[src][1] += 1
        by_source[src][0] += int(d["passed"])

    summary = {
        "total": len(details),
        "passed": passed,
        "completion_rate": _ratio(passed, len(details)),
        "avg_tokens": round(
            (llm.total_prompt_tokens + llm.total_completion_tokens) / len(details), 1
        )
        if details
        else 0.0,
        "avg_cost": round((llm.estimated_cost or 0.0) / len(details), 6)
        if details
        else 0.0,
        "by_source": {
            key: {"passed": v[0], "total": v[1], "rate": _ratio(v[0], v[1])}
            for key, v in sorted(by_source.items())
        },
        "citation": {"total": 0, "cited": 0, "rate": 0.0},
        "memory": {"probe_total": 0, "hit": 0, "leak": 0, "stale": 0, "hit_rate": 0.0},
        "escalation": _score_escalation(details),
        "handoff": {
            "escalations": sum(1 for d in details if d["escalated"]),
            "present": 0,
            "complete": 0,
            "complete_rate": 0.0,
            "ticket_id_present": 0,
            "missing": {},
            "supported": False,
        },
        "stops": dict(Counter(r for d in details for r in d["stop_reasons"])),
    }
    guard_stats = None
    if registry is not None:
        registry.write_stats()
        guard_stats = dict(registry.stats)

    return {
        "meta": {
            "adapter": "tau2_to_cs_tool_mapping",
            "guard_dir": guard_dir,
            "guard_mode": guard_mode,
            "guard_stats": guard_stats,
            "lossy": True,
            "mock_tools": True,
            "not_full_cs_agent": True,
            "suite": str(suite),
            "suite_sha256": _sha(suite),
            "split": split,
            "limit": limit,
            "model": cfg.model,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "notes": [
                "Only tool selection is scored; mock tools do not use real DB.",
                "tau2 exchange/return/modify are mapped to escalate.",
                "public-test is not run by default.",
            ],
        },
        "summary": summary,
        "usage": {
            "prompt_tokens": llm.total_prompt_tokens,
            "completion_tokens": llm.total_completion_tokens,
            "cost": llm.estimated_cost,
        },
        "details": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        default="evals/public_suite/scenarios_public_tool_cs.jsonl",
    )
    ap.add_argument("--split", default="public-dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--guard-dir", default="")
    ap.add_argument(
        "--guard-mode", choices=["off", "shadow", "active"], default="off"
    )
    ap.add_argument(
        "--shadow-out",
        default="shadow_stats_public_tool.json",
    )
    ap.add_argument(
        "--out",
        default="evals/results/public/public_tool_cs_dev.json",
    )
    args = ap.parse_args()

    report = run(
        Path(args.suite),
        args.split,
        args.limit,
        args.guard_dir,
        args.guard_mode,
        args.shadow_out,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
