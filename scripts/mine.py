"""Day 22 · failure mining.

读取一个或多个评测结果 JSON，调用 taxonomy.py 给失败打主标签，按
primary_class 聚类，输出 failure_clusters.json。

不调用 LLM，不改 Agent，不生成 active guard。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from taxonomy import EXTERNAL_CLASSES, classify_failure


DEFAULT_MIN_SUPPORT = 2

SEVERITY = {
    "escalation_miss": 3.0,
    "over_escalation": 2.5,
    "memory_miss": 2.5,
    "loop_handoff": 2.5,
    "tool_selection": 2.0,
    "tool_args": 2.0,
    "tool_error": 2.0,
    "policy_miss": 2.0,
    "retrieval_miss": 1.5,
    "generation": 1.5,
    "context_loss": 1.5,
    "judge_ambiguous": 0.0,
    "data_error": 0.0,
    "unknown": 0.0,
}

FIXABILITY = {
    "tool_selection": 1.0,
    "tool_args": 0.9,
    "tool_error": 0.7,
    "policy_miss": 0.8,
    "retrieval_miss": 0.8,
    "generation": 0.6,
    "escalation_miss": 0.9,
    "over_escalation": 0.9,
    "memory_miss": 0.7,
    "context_loss": 0.5,
    "loop_handoff": 0.7,
}

COST_RISK = {
    "tool_selection": 1.0,
    "tool_args": 0.8,
    "tool_error": 1.0,
    "policy_miss": 0.8,
    "retrieval_miss": 1.2,
    "generation": 0.8,
    "escalation_miss": 0.7,
    "over_escalation": 0.7,
    "memory_miss": 1.2,
    "context_loss": 0.8,
    "loop_handoff": 1.0,
}

CANDIDATE_TYPES = {
    "tool_selection": ["prompt", "tool_description", "router"],
    "tool_args": ["tool_schema", "router"],
    "tool_error": ["tool_fallback", "workflow"],
    "policy_miss": ["policy_KB_FAQ", "prompt", "verifier"],
    "retrieval_miss": ["retrieval", "query_rewrite", "context"],
    "generation": ["prompt", "verifier", "workflow"],
    "escalation_miss": ["policy", "router", "workflow"],
    "over_escalation": ["policy", "router"],
    "memory_miss": ["memory", "context"],
    "context_loss": ["context", "workflow"],
    "loop_handoff": ["workflow", "handoff"],
}


def _load_result(path: Path) -> tuple[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("memory_on", "memory_off"):
        if key in payload and isinstance(payload[key], dict):
            return key, payload[key]
    if "details" in payload:
        return "unknown", payload
    raise ValueError(f"无法识别结果结构: {path}")


def _load_scenarios(path: Path | None) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    scenarios = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            scenario = json.loads(line)
            scenarios[scenario["id"]] = scenario
    return scenarios


def _failure_key(source: Path, detail: dict) -> str:
    # 同一 scenario 在多个结果文件里出现时只计一次，避免把重复运行当支持度。
    return f"{detail.get('id')}"


def _cluster_sort_key(item: dict):
    return (-item["priority"], -item["count"], item["failure_class"])


def mine(
    result_paths: list[Path],
    scenarios_path: Path | None,
    min_support: int = DEFAULT_MIN_SUPPORT,
) -> dict:
    scenarios = _load_scenarios(scenarios_path)
    unique: dict[str, dict] = {}

    for path in result_paths:
        split, payload = _load_result(path)
        for detail in payload.get("details", []):
            if detail.get("passed"):
                continue
            key = _failure_key(path, detail)
            scenario = scenarios.get(detail.get("id"))
            classified = classify_failure(detail, scenario)
            classified["source_file"] = str(path)
            classified["source_split"] = split
            classified["scenario_tags"] = (scenario or {}).get("tags", [])
            if key in unique:
                # 同一场景只保留一次失败；补充来源，不重复计数。
                old = unique[key]
                old["sources"].add(str(path))
                if classified["secondary_class"] and not old.get("secondary_class"):
                    old["secondary_class"] = classified["secondary_class"]
                continue
            classified["sources"] = {str(path)}
            unique[key] = classified

    failures = list(unique.values())
    total = len(failures)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for item in failures:
        buckets[item["primary_class"]].append(item)

    clusters = []
    for failure_class, items in buckets.items():
        count = len(items)
        source_count = len({source for item in items for source in item["sources"]})
        external = failure_class in EXTERNAL_CLASSES
        candidate_allowed = not external and count >= min_support
        severity = SEVERITY.get(failure_class, 1.0)
        fixability = FIXABILITY.get(failure_class, 0.5)
        risk = COST_RISK.get(failure_class, 1.0)
        priority = round((count * severity * fixability) / max(risk, 0.1), 2)
        if external:
            candidate_reason = "external_class"
        elif count < min_support:
            candidate_reason = f"support<{min_support}"
        else:
            candidate_reason = "support_ok"

        secondary = Counter(
            item["secondary_class"]
            for item in items
            if item.get("secondary_class")
        )
        evidence = [
            {
                "id": item["id"],
                "source": item["source_file"],
                "secondary_class": item["secondary_class"],
                "failure_step": item["failure_step"],
                "calls": item["calls"],
                "evidence": item["evidence"],
                "diagnostic_only": not candidate_allowed,
            }
            for item in items[:20]
        ]

        clusters.append(
            {
                "cluster_id": f"cluster-{failure_class}",
                "failure_class": failure_class,
                "failure_step": items[0]["failure_step"],
                "count": count,
                "support_rate": round(count / total, 4) if total else 0.0,
                "source_count": source_count,
                "sources": sorted({source for item in items for source in item["sources"]}),
                "scenario_ids": [item["id"] for item in items],
                "secondary_classes": dict(secondary),
                "severity": severity,
                "fixability": fixability,
                "cost_risk": risk,
                "priority": priority,
                "candidate_allowed": candidate_allowed,
                "diagnostic_only": not candidate_allowed,
                "candidate_reason": candidate_reason,
                "candidate_types": [] if external else CANDIDATE_TYPES.get(failure_class, []),
                "evidence": evidence,
            }
        )

    clusters.sort(key=_cluster_sort_key)
    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "taxonomy_version": "v1",
            "min_support": min_support,
            "results": [str(path) for path in result_paths],
            "scenarios": str(scenarios_path) if scenarios_path else "",
            "note": "Only dev/public-dev should be mined. Held-out is validation only.",
        },
        "summary": {
            "total_failures": total,
            "clusters": len(clusters),
            "actionable_clusters": sum(1 for c in clusters if c["candidate_allowed"]),
            "diagnostic_only_clusters": sum(1 for c in clusters if c["diagnostic_only"]),
        },
        "clusters": clusters,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        nargs="+",
        default=["evals/results/B4_harness.json"],
        help="一个或多个评测结果 JSON",
    )
    ap.add_argument(
        "--scenarios",
        default="evals/scenarios.jsonl",
        help="场景 JSONL（用于 checks/tags）",
    )
    ap.add_argument(
        "--min-support",
        type=int,
        default=DEFAULT_MIN_SUPPORT,
        help="生成候选所需的最小失败支持度",
    )
    ap.add_argument(
        "--out",
        default="evals/results/failure_clusters.json",
        help="输出 cluster JSON",
    )
    args = ap.parse_args()

    result_paths = [Path(p) for p in args.results]
    report = mine(result_paths, Path(args.scenarios), args.min_support)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report["summary"]
    print(
        f"failures={s['total_failures']} "
        f"clusters={s['clusters']} "
        f"actionable={s['actionable_clusters']} "
        f"diagnostic={s['diagnostic_only_clusters']}"
    )
    for cluster in report["clusters"]:
        print(
            f"[{cluster['failure_class']}] "
            f"count={cluster['count']} "
            f"support={cluster['support_rate']:.1%} "
            f"priority={cluster['priority']} "
            f"candidate_allowed={cluster['candidate_allowed']} "
            f"reason={cluster['candidate_reason']} "
            f"ids={cluster['scenario_ids']}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
