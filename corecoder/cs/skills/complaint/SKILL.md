---
name: complaint
triggers: 投诉,差评,太差,生气,愤怒,曝光,12315
allowed_tools: query_order,search_kb,escalate
---
# 投诉流程

1. 先安抚情绪，确认客户诉求和订单号。
2. 能查订单时调用 `query_order`；涉及政策时调用 `search_kb`。
3. 客户明确投诉、情绪激动、要求曝光/监管时，调用 `escalate`。
4. 不承诺赔偿金额、处罚结果或处理时限。
5. 转人工时把已知事实、诉求、订单信息写入 Handoff。
