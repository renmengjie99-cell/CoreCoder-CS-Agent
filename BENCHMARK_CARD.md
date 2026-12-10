# BENCHMARK_CARD · CoreCoder-CS-Agent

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
| `evals/scenarios.jsonl` | `89d496fcbe7769b7e3e9433a6a801d8f8c715cc3cdd7a1061cd34f0429befd0c` |
| `evals/heldout_scenarios.jsonl` | `b333514a6646a0e3b121b128bc8eef2f2c10544f1a2f9b598d940f82a3e4b32c` |
| `evals/policy_probe.jsonl` | `4c43a975ac03d79c0f61e19d91193f3cadeb1ad77acab549bb67014b41b91b14` |
| `evals/rag_hard_dev.jsonl` | `238f9c006efc57b72fa29dffa90f4da7f95096c425c57efedb073a8c6aa323c8` |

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
