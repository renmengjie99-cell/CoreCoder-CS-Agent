"""Day 23: 回归闸门 + ledger。

用法：
    python scripts/gate.py \
      --before evals/results/B4_harness.json \
      --after evals/results/B5_guards.json \
      --candidate-id prompt_tool_guard_v1 \
      --reason "补 query_order -> search_kb 工具提示" \
      --ledger ledger.jsonl

规则（默认，可用参数覆盖）：
- 安全指标不能退化：over-escalation / no-escalation 不能增加，
  memory leak/stale 必须为 0，handoff 完整率不能下降；
- 总成功率下降不能超过 --max-success-drop；
- 任一来源切片下降不能超过 --max-slice-drop（切片样本 <5 不判）；
- after 样本数不能少于 before。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def load_report(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "memory_on" in payload:
        return payload["memory_on"]
    if "summary" in payload:
        return payload
    raise SystemExit(f"{path} 不是 eval 结果：缺少 summary/memory_on")


def summary_metrics(report: dict) -> dict:
    s = report["summary"]
    total = int(s.get("total", 0))
    passed = int(s.get("passed", 0))
    rate = s.get("completion_rate")
    if rate is None:
        rate = passed / total if total else 0.0

    esc = s.get("escalation") or {}
    handoff = s.get("handoff") or {}
    memory = s.get("memory") or {}
    citation = s.get("citation") or {}
    return {
        "total": total,
        "passed": passed,
        "success": round(float(rate), 4),
        "over_escalation": int(esc.get("over_escalation", esc.get("fp", 0)) or 0),
        "no_escalation": int(esc.get("no_escalation", esc.get("fn", 0)) or 0),
        "handoff_complete_rate": handoff.get("complete_rate"),
        "memory_leak": int(memory.get("leak", 0) or 0),
        "memory_stale": int(memory.get("stale", 0) or 0),
        "citation_rate": citation.get("rate"),
        "by_source": s.get("by_source") or {},
    }


def decide(
    before: dict,
    after: dict,
    *,
    max_success_drop: float = 0.02,
    max_slice_drop: float = 0.05,
    max_handoff_drop: float = 0.02,
) -> tuple[bool, list[str], dict, dict]:
    b = summary_metrics(before)
    a = summary_metrics(after)
    reasons: list[str] = []

    if a["total"] < b["total"]:
        reasons.append(f"after 样本数 {a['total']} < before {b['total']}")

    if a["success"] < b["success"] - max_success_drop:
        reasons.append(
            f"总成功率下降 {b['success']:.1%} -> {a['success']:.1%} "
            f"超过 {max_success_drop:.1%}"
        )

    if a["over_escalation"] > b["over_escalation"]:
        reasons.append(
            f"过度转人工增加 {b['over_escalation']} -> {a['over_escalation']}"
        )
    if a["no_escalation"] > b["no_escalation"]:
        reasons.append(
            f"漏转人工增加 {b['no_escalation']} -> {a['no_escalation']}"
        )
    if a["memory_leak"] > 0:
        reasons.append(f"memory leak = {a['memory_leak']}")
    if a["memory_stale"] > 0:
        reasons.append(f"memory stale = {a['memory_stale']}")

    bh, ah = b.get("handoff_complete_rate"), a.get("handoff_complete_rate")
    if bh is not None and ah is not None and ah < bh - max_handoff_drop:
        reasons.append(f"handoff 完整率下降 {bh:.1%} -> {ah:.1%}")

    for source in sorted(set(b["by_source"]) | set(a["by_source"])):
        bs = b["by_source"].get(source) or {}
        as_ = a["by_source"].get(source) or {}
        bt, at = int(bs.get("total", 0) or 0), int(as_.get("total", 0) or 0)
        if bt < 5 or at < 5:
            continue
        br = float(bs.get("rate", 0.0) or 0.0)
        ar = float(as_.get("rate", 0.0) or 0.0)
        if ar < br - max_slice_drop:
            reasons.append(
                f"切片 {source} 下降 {br:.1%} -> {ar:.1%} 超过 {max_slice_drop:.1%}"
            )

    return not reasons, reasons, b, a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--candidate-id", default="unnamed")
    ap.add_argument("--reason", default="")
    ap.add_argument("--ledger", default="ledger.jsonl")
    ap.add_argument("--max-success-drop", type=float, default=0.02)
    ap.add_argument("--max-slice-drop", type=float, default=0.05)
    ap.add_argument("--max-handoff-drop", type=float, default=0.02)
    ap.add_argument("--support", type=int, default=None)
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--failure-class", default="")
    ap.add_argument("--target-fix", default="")
    ap.add_argument("--trigger-precision", type=float, default=None)
    ap.add_argument("--heldout-gap", type=float, default=None)
    ap.add_argument("--commit", default="unknown")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    before = load_report(args.before)
    after = load_report(args.after)
    accepted, reasons, b, a = decide(
        before,
        after,
        max_success_drop=args.max_success_drop,
        max_slice_drop=args.max_slice_drop,
        max_handoff_drop=args.max_handoff_drop,
    )

    if args.support is not None and args.support < args.min_support:
        accepted = False
        reasons.append(
            f"support={args.support} < min_support={args.min_support}（单例不生成 active guard）"
        )

    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidate_id": args.candidate_id,
        "failure_class": args.failure_class,
        "target_fix": args.target_fix,
        "support": args.support,
        "reason": args.reason,
        "before": args.before,
        "after": args.after,
        "accepted": accepted,
        "reasons": reasons,
        "metrics_before": b,
        "metrics_after": a,
        "delta_success": round(a["success"] - b["success"], 4),
        "trigger_precision": args.trigger_precision,
        "heldout_generalization_gap": args.heldout_gap,
        "commit": args.commit,
    }

    print(json.dumps(entry, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("\n[dry-run] ledger 未写入")
    else:
        path = Path(args.ledger)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"\n[ledger] 写入 {path}")

    raise SystemExit(0 if accepted else 2)


if __name__ == "__main__":
    main()
