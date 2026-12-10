"""Day 22 · propose guard candidates from supported failure clusters.

规则：
- 只处理 failure_clusters.json 中 candidate_allowed=true 的 cluster；
- 单例/外部类只记录为 diagnostic，不生成候选；
- 只生成 draft，不激活、不改 prompt/policy/tool；
- 每个候选必须绑定 failure_ids，并给出 validation/risk；
- 为每个 eligible cluster 附带 null/random 对照（单独写到 report）。

运行：
    python scripts/propose.py \
      --clusters evals/results/failure_clusters.json \
      --out evals/results/candidates.jsonl \
      --report evals/results/proposal_report.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


TEMPLATES = {
    "tool_selection": {
        "prompt": {
            "trigger": "用户问题属于该失败 cluster 的意图/关键词",
            "action": "在回答前先选择并调用必要的查询/检索工具",
            "expected_fix": "减少因未调用正确工具导致的失败",
        },
        "tool_description": {
            "trigger": "模型需要判断是否调用该工具",
            "action": "在工具 description 中补充适用场景与反例边界",
            "expected_fix": "提高工具选择准确率",
        },
        "router": {
            "trigger": "输入命中该 cluster 的确定性意图",
            "action": "用 pre-tool router 强制走正确的工具序列",
            "expected_fix": "消除单点工具选择遗漏",
        },
    },
    "policy_miss": {
        "policy_KB_FAQ": {
            "trigger": "用户问题命中该政策主题",
            "action": "补充 KB/FAQ 条款，并要求回答引用对应 doc_id",
            "expected_fix": "减少政策条款缺失",
        },
        "prompt": {
            "trigger": "回答涉及该政策主题",
            "action": "增加回答必须覆盖的条件/例外/时效",
            "expected_fix": "减少政策回答不完整",
        },
        "verifier": {
            "trigger": "回答包含政策结论或时效承诺",
            "action": "用独立 verifier 检查事实与引用",
            "expected_fix": "拦截无依据政策结论",
        },
    },
    "retrieval_miss": {
        "retrieval": {
            "trigger": "query 命中该检索失败切片",
            "action": "调整 top_k/阈值或使用 hybrid 检索",
            "expected_fix": "提高正确文档召回",
        },
        "query_rewrite": {
            "trigger": "query 与 KB 词面重叠低",
            "action": "增加查询改写/同义词扩展",
            "expected_fix": "提高释义类 query 的召回",
        },
    },
    "generation": {
        "prompt": {
            "trigger": "回答属于该生成失败类型",
            "action": "增加输出结构/必含字段要求",
            "expected_fix": "减少漏关键事实",
        },
        "verifier": {
            "trigger": "回答包含高风险结论",
            "action": "检查答案是否覆盖必要证据与下一步",
            "expected_fix": "降低表达不完整",
        },
    },
    "escalation_miss": {
        "policy": {
            "trigger": "命中应转人工的确定性条件",
            "action": "在 policy 中强制 escalate",
            "expected_fix": "减少漏转",
        },
        "router": {
            "trigger": "用户诉求属于高风险意图",
            "action": "前置路由到转人工流程",
            "expected_fix": "减少漏转",
        },
    },
    "over_escalation": {
        "policy": {
            "trigger": "状态已知且政策明确",
            "action": "禁止仅因缺少非必要细节而转人工",
            "expected_fix": "减少过转",
        },
        "router": {
            "trigger": "命中已知状态/可自助处理条件",
            "action": "路由到自助回答路径",
            "expected_fix": "减少过转",
        },
    },
    "memory_miss": {
        "memory": {
            "trigger": "当前问题依赖历史事实",
            "action": "调整抽取/检索/注入规则",
            "expected_fix": "提高记忆命中",
        },
        "context": {
            "trigger": "记忆存在但被上下文装配截断",
            "action": "调整 memory 预算或注入顺序",
            "expected_fix": "减少记忆丢失",
        },
    },
    "loop_handoff": {
        "workflow": {
            "trigger": "重复工具/超步数/Handoff 不完整",
            "action": "增加停止条件或 Handoff 字段校验",
            "expected_fix": "减少死循环/交接缺失",
        },
    },
}


def _load_clusters(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _candidate(
    cluster: dict,
    guard_type: str,
    index: int,
    *,
    template: dict | None = None,
) -> dict:
    template = template or {}
    failure_class = cluster["failure_class"]
    ids = cluster.get("scenario_ids", [])
    return {
        "candidate_id": f"cand-{failure_class}-{guard_type}-{index:03d}",
        "status": "draft",
        "active": False,
        "failure_class": failure_class,
        "failure_ids": ids,
        "support_count": cluster.get("count", len(ids)),
        "guard_type": guard_type,
        "trigger": template.get("trigger", "待补充"),
        "action": template.get("action", "待补充"),
        "expected_fix": template.get(
            "expected_fix", f"降低 {failure_class} 失败"
        ),
        "risk": "可能误触发、增加 token/工具调用或影响其他切片，必须 gate 验证",
        "validation": (
            "单候选应用后重跑 dev/public-dev；目标 cluster 改善，"
            "总体 TSR 不显著下降，安全/过转不增加；再到 held-out 验证"
        ),
        "source_cluster": cluster.get("cluster_id"),
        "priority": cluster.get("priority"),
        "control": None,
    }


def _controls(cluster: dict) -> list[dict]:
    ids = cluster.get("scenario_ids", [])
    return [
        {
            "candidate_id": f"control-null-{cluster['failure_class']}",
            "status": "control",
            "active": False,
            "failure_class": cluster["failure_class"],
            "failure_ids": ids,
            "guard_type": "null_guard",
            "trigger": "不触发",
            "action": "不做任何改变",
            "expected_fix": "用于验证 gate 不会把随机波动当成收益",
            "risk": "none",
            "validation": "与真实候选相同的评测流程",
            "control": "null_guard",
        },
        {
            "candidate_id": f"control-random-{cluster['failure_class']}",
            "status": "control",
            "active": False,
            "failure_class": cluster["failure_class"],
            "failure_ids": ids,
            "guard_type": "random_prompt_edit",
            "trigger": "随机/无语义相关触发",
            "action": "只做一次无语义 prompt 改写",
            "expected_fix": "用于验证收益不是随机 prompt 变化",
            "risk": "非目标切片可能波动",
            "validation": "与真实候选相同的评测流程",
            "control": "random_prompt_edit",
        },
    ]


def propose(clusters_report: dict, max_per_cluster: int = 3) -> tuple[list[dict], list[dict], dict]:
    candidates = []
    controls = []
    skipped = []
    for cluster in clusters_report.get("clusters", []):
        if not cluster.get("candidate_allowed"):
            skipped.append(
                {
                    "cluster_id": cluster.get("cluster_id"),
                    "failure_class": cluster.get("failure_class"),
                    "reason": cluster.get("candidate_reason")
                    or "candidate_allowed=false",
                }
            )
            continue

        allowed_types = cluster.get("candidate_types") or []
        templates = TEMPLATES.get(cluster.get("failure_class"), {})
        made = 0
        for guard_type in allowed_types[:max_per_cluster]:
            template = templates.get(guard_type)
            if template is None:
                continue
            made += 1
            candidates.append(
                _candidate(cluster, guard_type, made, template=template)
            )
        controls.extend(_controls(cluster))

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": clusters_report.get("meta", {}),
        "summary": {
            "clusters": len(clusters_report.get("clusters", [])),
            "eligible": sum(
                1 for c in clusters_report.get("clusters", [])
                if c.get("candidate_allowed")
            ),
            "candidates": len(candidates),
            "controls": len(controls),
            "skipped": len(skipped),
        },
        "skipped": skipped,
        "candidates": candidates,
        "controls": controls,
        "note": "Draft only. Do not activate without shadow/gate/ledger.",
    }
    return candidates, controls, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--clusters",
        default="evals/results/failure_clusters.json",
    )
    ap.add_argument(
        "--out",
        default="evals/results/candidates.jsonl",
    )
    ap.add_argument(
        "--report",
        default="evals/results/proposal_report.json",
    )
    ap.add_argument("--max-per-cluster", type=int, default=3)
    args = ap.parse_args()

    clusters_report = _load_clusters(Path(args.clusters))
    candidates, controls, report = propose(
        clusters_report, max_per_cluster=args.max_per_cluster
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in candidates),
        encoding="utf-8",
    )
    report_path = Path(args.report)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    s = report["summary"]
    print(
        f"clusters={s['clusters']} eligible={s['eligible']} "
        f"candidates={s['candidates']} controls={s['controls']} skipped={s['skipped']}"
    )
    for item in report["skipped"]:
        print(
            f"[SKIP] {item['failure_class']} "
            f"reason={item['reason']}"
        )
    print(f"wrote {out}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
