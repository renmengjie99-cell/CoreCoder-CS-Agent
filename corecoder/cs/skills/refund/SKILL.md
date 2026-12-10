---
name: refund
triggers: 退款,退钱,退货退款,退款进度,到账
allowed_tools: query_order,query_product,search_kb,escalate
---
# 退款流程

1. 先调用 `query_order` 确认订单状态、支付状态、退款状态。
2. 涉及退款政策/时效时调用 `search_kb`，回答必须引用 `[KB#doc_id]`。
3. 已发货订单不能直接退款，按退货流程处理。
4. 退款金额/进度无法从工具确认时，调用 `escalate`，不要编造到账时间。
5. 不在回复中承诺工具结果之外的退款时限。
