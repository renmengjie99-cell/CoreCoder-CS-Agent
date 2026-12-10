---
name: warranty
triggers: 保修,维修,坏了,故障,换货,保修期
allowed_tools: query_order,query_product,search_kb,escalate
---
# 保修流程

1. 先调用 `query_order` 确认订单/签收时间，必要时 `query_product` 确认型号。
2. 调用 `search_kb` 查保修期限和保修条件，回答引用 `[KB#doc_id]`。
3. 人为损坏、超出保修期、缺配件等情形必须按 KB 说明，不得自行放宽。
4. 是否符合保修无法确认时，调用 `escalate`。
5. 不承诺免费维修/换新，除非 KB 明确支持。
