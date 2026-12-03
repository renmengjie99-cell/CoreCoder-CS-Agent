from ..permissions import Permission


class CSPermission(Permission):
    # 查询类工具只读；escalate 会写工单，仍需要用户确认
    READ_ONLY = Permission.READ_ONLY | {"query_product", "query_order", "search_kb"}
