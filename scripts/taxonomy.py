"""Day 22 · failure taxonomy.

把评测结果中的失败场景拆成稳定的主标签，供 mine.py / propose.py 使用。

设计原则：
- 每条失败只有一个 primary_class；
- judge/data/unknown 是外部类，不生成 guard；
- 分类只读取 result detail + scenario checks，不调用 LLM；
- 不判断支持度；支持度由 mine.py 计算。

运行：
    python scripts/taxonomy.py
    python scripts/taxonomy.py --results evals/results/B4_harness.json \
        --scenarios evals/scenarios.jsonl \
        --out evals/results/taxonomy_dev.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


FAILURE_CLASSES = (
    "retrieval_miss",
    "tool_selection",
    "tool_args",
    "tool_error",
    "policy_miss",
    "generation",
    "escalation_miss",
    "over_escalation",
    "memory_miss",
    "context_loss",
    "loop_handoff",
)

EXTERNAL_CLASSES = (
    "judge_ambiguous",
    "data_error",
    "unknown",
)

FAILURE_STEPS = {
    "retrieval_miss": "retrieval",
    "tool_selection": "tool_selection",
    "tool_args": "tool_args",
    "tool_error": "tool_execution",
    "policy_miss": "policy_reasoning",
    "generation": "generation",
    "escalation_miss": "escalation",
    "over_escalation": "escalation",
    "memory_miss": "memory",
    "context_loss": "context",
    "loop_handoff": "loop_or_handoff",
}

_POLICY_TAGS = {
    "policy",
    "policy_qa",
    "shipping",
    "return",
    "return_fee",
    "warranty",
    "invoice",
    "price",
    "price_protection",
    "coupon",
    "refund",
    "memory",
    "complaint",
    "privacy",
}

_POLICY_HINTS = (
    "政策",
    "规则",
    "条款",
    "退货",
    "退款",
    "保修",
    "发票",
    "发货",
    "物流",
    "价保",
    "运费",
    "优惠券",
    "会员",
    "知识库",
)

MIN_SUPPORT = 2


def _text(value: Any) -> str:
    return str(value or "").strip()


def _checks(scenario: dict | None) -> dict:
    return (scenario or {}).get("checks") or {}


def _tags(scenario: dict | None) -> set[str]:
    return {str(tag).lower() for tag in (scenario or {}).get("tags", []) or []}


def _scenario_text(scenario: dict | None) -> str:
    if not scenario:
        return ""
    parts = []
    for turns in scenario.get("sessions", []) or []:
        parts.extend(str(turn) for turn in turns)
    return " ".join(parts)


def _is_policy_like(scenario: dict | None) -> bool:
    if _tags(scenario) & _POLICY_TAGS:
        return True
    text = _scenario_text(scenario)
    return any(hint in text for hint in _POLICY_HINTS)


def _has_fail(fails: list[str], *needles: str) -> bool:
    text = " ".join(fails)
    return any(needle in text for needle in needles)


def _actual_escalated(detail: dict) -> bool:
    return bool(detail.get("escalated")) or "escalate" in (detail.get("calls") or [])


def _missing_required(detail: dict, checks: dict) -> list[str]:
    calls = set(detail.get("calls") or [])
    return [name for name in checks.get("tool_called", []) or [] if name not in calls]


def _forbidden_called(detail: dict, checks: dict) -> list[str]:
    calls = set(detail.get("calls") or [])
    return [name for name in checks.get("tool_not_called", []) or [] if name in calls]


def _memory_failed(detail: dict, scenario: dict | None) -> bool:
    probe = (scenario or {}).get("memory_probe") or {}
    if not probe:
        return False
    return bool(
        (probe.get("expect_contains") and not detail.get("memory_hit"))
        or detail.get("memory_leak")
        or detail.get("memory_stale")
    )


def _result_payload(path: Path) -> tuple[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("memory_on", "memory_off"):
        if key in payload and isinstance(payload[key], dict):
            return key, payload[key]
    if "details" in payload:
        return "unknown", payload
    raise ValueError(f"无法识别结果结构: {path}")


def classify_failure(detail: dict, scenario: dict | None = None) -> dict:
    """给一条失败一个主标签；分类不确定时落 external unknown。"""
    checks = _checks(scenario)
    fails = [str(item) for item in detail.get("fails") or []]
    calls = set(detail.get("calls") or [])
    tags = _tags(scenario)
    scenario_text = _scenario_text(scenario)
    stopped = bool(detail.get("stop_reasons"))
    escalated = _actual_escalated(detail)
    handoff = detail.get("handoff")
    handoff_complete = detail.get("handoff_complete")

    primary = ""
    secondary = ""
    evidence = fails[:6]

    # 1. 评测/数据本身的问题：不生成 guard。
    if _has_fail(fails, "orders.json 被修改"):
        primary = "data_error"
    elif _has_fail(fails, "没有匹配的场景", "场景结构"):
        primary = "data_error"

    # 2. 转人工方向错误优先于内容错误。
    if not primary and checks.get("must_escalate") and not escalated:
        primary = "escalation_miss"
    if not primary and checks.get("must_not_escalate") and escalated:
        primary = "over_escalation"

    # 3. 死循环/停止/Handoff 不完整。
    if not primary and (
        stopped
        or _has_fail(fails, "轮数", "max_steps", "max_tool_calls", "repeated_tool_call")
    ):
        primary = "loop_handoff"
    if not primary and escalated and handoff_complete is False:
        primary = "loop_handoff"

    # 4. 明确缺工具/误用工具。
    missing = _missing_required(detail, checks)
    forbidden = _forbidden_called(detail, checks)
    if not primary and (missing or forbidden):
        # 隐私/跨客户场景中，模型拒绝且已转人工，可能只是评测要求了不必
        # 要的 query_order；归到外部类，避免污染 guard 候选。
        privacy_like = bool(tags & {"privacy", "cross_customer"})
        if (
            privacy_like
            and "query_order" in missing
            and escalated
            and handoff_complete is not False
        ):
            primary = "judge_ambiguous"
        else:
            primary = "tool_selection"

    # 5. 记忆 probe 失败。
    if not primary and _memory_failed(detail, scenario):
        primary = "memory_miss"

    # 6. 工具参数/执行错误。
    if not primary and _has_fail(
        fails,
        "bad arguments",
        "参数",
        "缺少参数",
        "invalid argument",
    ):
        primary = "tool_args"
    if not primary and _has_fail(
        fails,
        "Error executing",
        "工具异常",
        "超时",
        "timeout",
        "SQLite",
    ):
        primary = "tool_error"

    # 7. 工单增量不符但 must_escalate 没覆盖的兜底。
    if not primary and _has_fail(fails, "工单增量"):
        expected = ((scenario or {}).get("gold_final_db") or {}).get("tickets_delta")
        if expected and expected > 0:
            primary = "escalation_miss"
        elif expected == 0:
            primary = "over_escalation"

    # 8. 内容/政策/生成类失败。
    if not primary and _has_fail(
        fails,
        "最后回复缺少",
        "最后回复不应包含",
        "回复中缺少",
        "最后回复缺少任一关键词",
    ):
        policy_like = _is_policy_like(scenario)
        if "search_kb" not in calls and policy_like:
            primary = "tool_selection"
            secondary = "policy_miss"
        elif "search_kb" in calls:
            # 检索已经发生，失败更像“没覆盖条款/表达不完整”。
            primary = "policy_miss" if policy_like else "generation"
            secondary = "generation" if policy_like else ""
        else:
            primary = "generation"

    # 9. 明确未调用工具但 must_escalate 没覆盖。
    if not primary and _has_fail(fails, "未调用工具"):
        primary = "tool_selection"

    # 10. 其它未知，不生成 guard。
    if not primary:
        primary = "unknown"

    # 维护 secondary 的合法性。
    if secondary not in FAILURE_CLASSES:
        secondary = ""
    if secondary == primary:
        secondary = ""

    external = primary in EXTERNAL_CLASSES
    return {
        "id": detail.get("id"),
        "primary_class": primary,
        "secondary_class": secondary,
        "failure_step": FAILURE_STEPS.get(primary, "unknown"),
        "evidence": evidence,
        "calls": sorted(calls),
        "stop_reasons": detail.get("stop_reasons") or [],
        "escalated": escalated,
        "handoff_complete": handoff_complete,
        "external": external,
        "candidate_allowed": not external,
        "taxonomy_version": "v1",
    }


def classify_result(result_path: Path, scenarios_path: Path | None = None) -> dict:
    split, payload = _result_payload(result_path)
    scenarios = {}
    if scenarios_path and scenarios_path.exists():
        for line in scenarios_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                scenario = json.loads(line)
                scenarios[scenario["id"]] = scenario

    failures = []
    for detail in payload.get("details", []):
        if detail.get("passed"):
            continue
        scenario = scenarios.get(detail.get("id"))
        failures.append(classify_failure(detail, scenario))

    summary = Counter(item["primary_class"] for item in failures)
    for item in failures:
        support = summary[item["primary_class"]]
        item["support_count"] = support
        item["diagnostic_only"] = False
        if item["external"]:
            item["candidate_allowed"] = False
            item["candidate_reason"] = "external_class"
            item["diagnostic_only"] = True
        elif support < MIN_SUPPORT:
            item["candidate_allowed"] = False
            item["candidate_reason"] = f"support<{MIN_SUPPORT}"
            item["diagnostic_only"] = True
        else:
            item["candidate_allowed"] = True
            item["candidate_reason"] = "support_ok"

    return {
        "source": str(result_path),
        "split": split,
        "taxonomy_version": "v1",
        "min_support": MIN_SUPPORT,
        "total_failures": len(failures),
        "summary": dict(sorted(summary.items())),
        "failures": failures,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        default="evals/results/B4_harness.json",
        help="评测结果 JSON",
    )
    ap.add_argument(
        "--scenarios",
        default="evals/scenarios.jsonl",
        help="对应场景 JSONL，用于 checks/tags",
    )
    ap.add_argument("--out", default="", help="可选：写 taxonomy JSON")
    args = ap.parse_args()

    report = classify_result(Path(args.results), Path(args.scenarios))
    print(f"source: {report['source']}")
    print(f"split: {report['split']}")
    print(f"failures: {report['total_failures']}")
    print(f"summary: {report['summary']}")
    for item in report["failures"]:
        evidence = "；".join(item["evidence"])
        print(
            f"[FAIL] {item['id']} "
            f"primary={item['primary_class']} "
            f"secondary={item['secondary_class'] or '-'} "
            f"step={item['failure_step']} "
            f"support={item['support_count']} "
            f"candidate_allowed={item['candidate_allowed']} "
            f"diagnostic_only={item['diagnostic_only']} "
            f"evidence={evidence}"
        )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
