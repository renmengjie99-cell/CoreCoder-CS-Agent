# PUBLIC_DATA_CARD · CoreCoder-CS-Agent

- 生成日期：2026-12-09
- 用途：Day22 public-data smoke，不是最终 public benchmark
- 状态：smoke only；raw 数据不进 git

## Sources

| Source | URL | Language | License | Local file | Smoke rows |
|---|---|---|---|---:|---:|
| CLINC150 | https://github.com/clinc/oos-eval | en | CC-BY-3.0 | `public_data/raw/clinc150/data_full.json` | 12 |
| MASSIVE zh-CN | https://huggingface.co/datasets/AmazonScience/massive | zh-CN | CC-BY-4.0 | `public_data/raw/massive/1.0/data/zh-CN.jsonl` | 6 |
| τ²-bench retail | https://github.com/sierra-research/tau2-bench | en | MIT | `public_data/raw/tau2/.../retail/tasks.json` | 5 |

## Smoke output

- `evals/public_suite/scenarios_public_smoke.jsonl`（23 条）
- `public_data/processed/public_smoke.jsonl`
- `public_data/manifests/datasets.json`
- `evals/results/public/public_data_smoke.json`

## Public suite output

### Capped suite（早期低成本 public dev/test）

- `evals/public_suite/scenarios_public_intent.jsonl`：800 条（CLINC150 400 + MASSIVE zh-CN 400）
  - public-dev：400 条
  - public-test：400 条
- `evals/public_suite/scenarios_public_tool.jsonl`：112 条 τ²-bench retail
  - public-dev：72 条
  - public-test：40 条
- `public_data/manifests/public_suite.json`

### Full suite（后续完整运行）

- `evals/public_suite/scenarios_public_intent_full.jsonl`：13,607 条
  - CLINC150：8,600 条
  - MASSIVE zh-CN：5,007 条
  - public-dev：5,133 条
  - public-test：8,474 条
- `evals/public_suite/scenarios_public_tool_full.jsonl`：112 条 τ²-bench retail
- `public_data/manifests/public_suite_full.json`

> Full suite 只是数据转换结果，不代表已经跑过模型。public-test 冻结，不用于调 prompt。τ²-bench 有 2 条无 action 的任务被排除，tool suite 为 112 条。

## Intent pilot（2026-12-09，public-dev）

| 实验 | 样本 | accuracy | in-scope | OOS reject | cost |
|---|---:|---:|---:|---:|---:|
| CLINC150 baseline | 100 | 94.0% | 96.6% | 72.7% | $0.0186 |
| MASSIVE baseline | 100 | 85.0% | 85.0% | — | $0.0113 |
| MASSIVE label_desc | 100 | 86.0% | 86.0% | — | $0.0279 |
| MASSIVE contrast_only | 100 | 83.0% | 83.0% | — | $0.0143 |
| **Day23 public-dev 400** | **400** | **90.5%** | **90.8%** | **87.5%** | **$0.0598** |

- Day23 400 条：CLINC150 94.5%（189/200）、MASSIVE 86.5%（173/200）、OOS 87.5%（35/40）；这是 public-dev 检查点，不是 public-test final。
- MASSIVE `label_desc` 净 +1 条，McNemar p=1.0，但 prompt token 约 2.7 倍；不采纳。
- MASSIVE `contrast_only` 降到 83%，不采纳。
- 当前保留 baseline；这些是 zero-shot intent classifier 结果，不是完整 CS Agent 工具/RAG/转人工准确率。
- 第一次 CLINC 20 条全为 `translate`，是采样偏差，已用 stratified 重跑；20 条结果不作为准确率结论。

## Tool mapping baseline（2026-12-10，public-dev）

τ²-bench 112 条映射到 4 个 CS 工具（lossy）：

```text
get_order_details / find_user_id_* / get_user_details -> query_order
get_product_details / get_item_details -> query_product
exchange / return / modify / cancel / transfer -> escalate
```

| 实验 | 样本 | tool selection | 说明 |
|---|---:|---:|---|
| no-guard baseline | 72 | 14/72 = 19.4% | 单次波动 14/11/9 |
| candidate1 | 72 | 20/72 = 27.8% | gate 拒绝：过转 0→1 |
| candidate2 | 72 | 22/72 = 30.6% | gate 接受；held-out 后退化回滚 |
| oracle / empty | 112 | 112/112；0/112 | 判分器 sanity |

- 这是工具选择 baseline，不是完整 CS Agent 任务成功率。
- 107/112 任务期望 `escalate`，映射 lossy；public-test 40 未跑。
- candidate2 在 B5 dev 40/40，但 held-out 19/20→18/20，已回滚；active guard=0。

### 映射公平性（1-3 细化）

`public_tool_mapping_quality.json`：

```text
fair_query_only = 0/112
mixed_identity_missing = 66
tool_missing_action = 46
```

结论：tau2 112/112 都需要我们没有的工具，**不能把它的失败算成模型选错**。  
因此新增中文 public-dev CS 场景：`evals/public_dev_cs_scenarios.jsonl` 18 条。

| 实验 | 样本 | 完成率 | 说明 |
|---|---:|---:|---|
| 中文 public-dev baseline | 18 | 15/18 = 83.3% | tool_selection support=2 |
| candidate3 active | 18 | 16/18 = 88.9% | 目标 cluster 消失；pdev-004/010 仍在 |

中文场景是 public-dev 合成场景，不是 public-test；public-test 仍未跑。

### Day25 adapter smoke

`evals/results/public/benchmarks/adapter_smoke.json`：

```text
tau2_retail: 10 条 schema pass
bfcl: pending（raw 未下载）
```

BFCL 没有数据就不跑模型，不伪造分数；τ² 只做 schema smoke，不计入 CS Agent 成功率。

## 口径

- CLINC150 只测英文 intent/OOS；
- MASSIVE zh-CN 只测中文 intent；
- τ²-bench retail 只测英文 tool/task 结构；
- 不把英文数据冒充中文客服；
- 不合成一个总分；
- 没有 JDDC 真实客服对话，这是当前缺口。

## 已知缺口

- 未跑 public model eval；
- intent/tool suite 已转换 capped + full 两版；RAG suite 未接入；
- 未接入 DuReader 和公开法规 KB；
- raw 文件未纳入版本控制；
- 英文数据只证明能力，不证明中文客服效果。
