"""Day22 prep: freeze B4 and build S4 RAG/memory checkpoints.

This script only reads existing eval JSON. It does not call an LLM or run eval.
"""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def summary_of(name: str, split: str = "memory_on") -> dict:
    data = load(name)
    return {
        "source": f"evals/results/{name}",
        "meta": data.get("meta", {}),
        "summary": data[split]["summary"],
    }


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_b4() -> None:
    data = load("B4_dev_memory_on_final.json")
    data["meta"]["frozen"] = True
    data["meta"]["freeze_date"] = "2026-12-09"
    data["meta"]["freeze_source"] = "evals/results/B4_dev_memory_on_final.json"
    data["meta"]["freeze_note"] = (
        "B4 dev frozen for Day22+ mining/gate. "
        "Held-out is separate and must not be mined."
    )
    (RESULTS / "B4_harness.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def baseline_evolve() -> None:
    baseline = {
        "meta": {
            "version": "v1",
            "freeze_date": "2026-12-09",
            "source": "B1/B2/B3/B4 result JSON",
            "purpose": "Frozen baseline for failure mining and guard evolution",
            "note": "B4 dev is the primary evolution baseline; held-out is validation only.",
        },
        "baselines": {
            "B1": summary_of("B1_official.json", "memory_off"),
            "B2": summary_of("B2_rag.json", "memory_off"),
            "B3_memory": {
                "cross_session_off": summary_of("B3_memory_off.json", "memory_off"),
                "cross_session_on": summary_of("B3_memory_on.json", "memory_on"),
                "business_off": summary_of("B3_business_memory_off.json", "memory_off"),
                "business_on": summary_of("B3_business_memory_on.json", "memory_on"),
                "safety": summary_of("B3_memory_safety_smoke.json", "memory_on"),
            },
            "B4_dev": summary_of("B4_dev_memory_on_final.json", "memory_on"),
            "B4_heldout": summary_of("B4_heldout_after_privacy.json", "memory_off"),
        },
    }
    (RESULTS / "baseline_evolve.json").write_text(
        json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def rag_checkpoint() -> None:
    recall_v = load("rag_recall_vector_400.json")
    recall_k = load("rag_recall_keyword_dev.json")
    hard_v = load("rag_hard_vector.json")
    hard_k = load("rag_hard_keyword.json")
    b1 = load("B1_official.json")
    b2 = load("B2_rag.json")

    rag = {
        "checkpoint": {
            "name": "S4-rag-dev",
            "version": "v0",
            "date": "2026-12-09",
            "status": "partial",
            "scope": "internal synthetic dev; public RAG dev pending",
        },
        "sources": {
            "recall_vector_400": "evals/results/rag_recall_vector_400.json",
            "recall_keyword": "evals/results/rag_recall_keyword_dev.json",
            "hard_vector": "evals/results/rag_hard_vector.json",
            "hard_keyword": "evals/results/rag_hard_keyword.json",
            "B1_citation": "evals/results/B1_official.json",
            "B2_citation": "evals/results/B2_rag.json",
        },
        "metrics": {
            "recall_dev": {
                "corpus_total": 60,
                "evaluated_split": "dev",
                "evaluated_total": 30,
                "heldout_status": "30 held-out queries exist but not included in this result file",
                "vector_400": recall_v["summary"],
                "keyword": recall_k["summary"],
            },
            "hard_15": {
                "vector": hard_v["summary"],
                "keyword": hard_k["summary"],
                "cases": hard_v.get("details", []),
            },
            "citation": {
                "B1": b1["memory_off"]["summary"].get("citation", {}),
                "B2": b2["memory_off"]["summary"].get("citation", {}),
                "notes_non_escalation": {
                    "B1": 0.941,
                    "B2": 0.947,
                    "source": "notes/day17-rag-eval.md",
                },
            },
        },
        "blocking_issues": [],
        "conclusion": (
            "RAG recall/citation has no observed systemic blocker on internal "
            "synthetic dev; public RAG dev and citation fidelity are still pending."
        ),
        "caveats": [
            "This is S4-v0: internal synthetic data, not public/real data.",
            "Citation numbers are coverage, not citation fidelity.",
            "Hard-set refusal accuracy is only 0.5 for vector and 0.0 for keyword; do not treat as solved.",
        ],
    }
    (RESULTS / "rag_dev.json").write_text(
        json.dumps(rag, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def memory_checkpoint() -> None:
    mem_off = load("B3_memory_off.json")
    mem_on = load("B3_memory_on.json")
    biz_off = load("B3_business_memory_off.json")
    biz_on = load("B3_business_memory_on.json")
    safety = load("B3_memory_safety_smoke.json")

    memory = {
        "checkpoint": {
            "name": "S4-memory-probe",
            "version": "v0",
            "date": "2026-12-09",
            "status": "partial",
            "scope": "internal synthetic memory scenarios; held-out memory pending",
        },
        "sources": {
            "cross_session_off": "evals/results/B3_memory_off.json",
            "cross_session_on": "evals/results/B3_memory_on.json",
            "business_off": "evals/results/B3_business_memory_off.json",
            "business_on": "evals/results/B3_business_memory_on.json",
            "safety": "evals/results/B3_memory_safety_smoke.json",
        },
        "metrics": {
            "cross_session": {
                "off": mem_off["memory_off"]["summary"],
                "on": mem_on["memory_on"]["summary"],
            },
            "business": {
                "off": biz_off["memory_off"]["summary"],
                "on": biz_on["memory_on"]["summary"],
            },
            "safety": safety["memory_on"]["summary"],
        },
        "blocking_issues": [],
        "conclusion": (
            "No cross-customer leak or stale-fact error observed in the current "
            "memory smoke; held-out memory and repeated runs are pending."
        ),
        "caveats": [
            "The 10 cross-session and 5 business scenarios were edited during debugging; they are not unbiased held-out.",
            "mem-009 uses a seeded commitment; it tests retrieval/injection, not extraction stability.",
            "No 3-run repeats.",
        ],
    }
    (RESULTS / "memory_probe.json").write_text(
        json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def benchmark_card() -> None:
    card = f"""# BENCHMARK_CARD · CoreCoder-CS-Agent

- 版本：`cs-bench-v1.0`
- 冻结日期：2026-12-09
- 模型：`deepseek-chat`（temperature=0）
- 主基线：B1 keyword 33/40；B4 policy/stop/handoff 39/40
- B4 dev 结果：`evals/results/B4_harness.json`

## Split

| Split | 文件 | 数量 | 用途 |
|---|---|---:|---|
| dev | `evals/scenarios.jsonl` | 40 | 迭代/回归 |
| held-out | `evals/heldout_scenarios.jsonl` | 20 | 最终泛化验证，不参与挖掘 |
| policy probe | `evals/policy_probe.jsonl` | 16 | RAG 价值补充证明 |
| RAG hard | `evals/rag_hard_dev.jsonl` | 15 | 检索难例 |

## SHA256

| 文件 | SHA256 |
|---|---|
| `evals/scenarios.jsonl` | `{sha(ROOT / 'evals/scenarios.jsonl')}` |
| `evals/heldout_scenarios.jsonl` | `{sha(ROOT / 'evals/heldout_scenarios.jsonl')}` |
| `evals/policy_probe.jsonl` | `{sha(ROOT / 'evals/policy_probe.jsonl')}` |
| `evals/rag_hard_dev.jsonl` | `{sha(ROOT / 'evals/rag_hard_dev.jsonl')}` |

## 判分口径

- `checks.tool_called` / `tool_not_called`
- `last_reply_contains` / `last_reply_contains_any` / `last_reply_not_contains`
- `must_escalate` / `must_not_escalate`
- `gold_final_db.orders_unchanged` / `tickets_delta`
- citation、memory hit/leak/stale、handoff complete
- TSR = 通过场景 / 总场景

## 冻结规则

- held-out 不参与失败挖掘、候选生成或 prompt 调参；
- B4 dev 冻结为 `B4_harness.json`，作为 Day22+ 的 evolution baseline；
- 任何改 prompt/policy/tool 后必须重跑并记录新 version；
- 公开数据与内部 synthetic 分开报，不合成总分。

## 已知缺口

- 内部数据为合成/改写，不是真实客服日志；
- 没有 3 次重复运行；
- public split 尚未接入；
- citation fidelity 未做人工审计。
"""
    (ROOT / "BENCHMARK_CARD.md").write_text(card, encoding="utf-8")


def main() -> None:
    freeze_b4()
    baseline_evolve()
    rag_checkpoint()
    memory_checkpoint()
    benchmark_card()
    for path in (
        RESULTS / "B4_harness.json",
        RESULTS / "baseline_evolve.json",
        RESULTS / "rag_dev.json",
        RESULTS / "memory_probe.json",
        ROOT / "BENCHMARK_CARD.md",
    ):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
