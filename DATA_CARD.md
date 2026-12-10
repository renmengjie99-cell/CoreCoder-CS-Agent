# DATA_CARD · CoreCoder-CS-Agent

## 1. 数据集概览

| 数据集 | 文件 | 规模 | 用途 |
|---|---|---:|---|
| 商品目录 | `data/cs/products.json` | 30 SKU | 工具后端 |
| 订单库 | `data/cs/orders.json` | 30 张 | 工具后端 |
| 知识库 | `data/cs/kb/*.md` | 8 份 | RAG |
| 评测集 | `evals/scenarios.jsonl` | 40 条 dev | baseline/消融 |
| 冻结验证集 | `evals/heldout_scenarios.jsonl` | 20 条 held-out | 最终泛化验证，不参与挖掘/调参 |
| 政策探针 | `evals/policy_probe.jsonl` | 16 条 | 区分有无 RAG |
| RAG 难例 | `evals/rag_hard_dev.jsonl` | 15 条 | 检索难例 |
| 记忆消融 | `evals/memory_scenarios.jsonl` / `memory_business_scenarios.jsonl` / `memory_safety_scenarios.jsonl` | 10 / 5 / 2 | 跨会话、业务、安全 |

## 2. 来源与许可

| 来源 | 版本/commit | 许可 | 用途 | 是否分发原文 |
|---|---|---|---|---|
| τ²-bench retail | 结构参考 | MIT | 商品/订单 schema、任务结构 | 否 |
| Olist | Kaggle | CC BY-NC-SA 4.0 | 订单状态分布参考 | 否 |
| 国家法律法规数据库 | 2026-12 | 公开 | 退换货/发票/隐私政策 | 法规可引用 |
| 本项目 SOP | 自写 | 项目内使用 | 物流/价保/转人工规则 | 是 |

## 3. 真实 / 改造 / 合成比例

- 真实客户数据：0%
- 公开数据/结构改造：30%（schema 与状态分布）
- 纯合成：70%
- 不含真实客户个人信息；不含 JDDC 原文。

## 4. 复现

```bash
python scripts/build_cs_data.py --seed 42
python scripts/expand_cs_data.py --seed 42
```

> `build_cs_data.py` 生成 10 SKU / 10 订单的基础集；`expand_cs_data.py` 扩到 30 / 30，并把所有已签收订单的 `return_deadline` 统一为“签收 + 7 天”。

## 5. 限制

- 单品类（耳机/音频）、单语言（中文）
- 订单和商品为合成数据，不代表真实企业业务
- KB 中物流/价保/会员规则为项目设定，不是任何平台的真实政策
- 评测规模有限，结论只适用于本项目设定
