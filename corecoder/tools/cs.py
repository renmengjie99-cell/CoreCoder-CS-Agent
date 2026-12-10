"""客服场景工具。execute 必须返回 str。"""

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import ClassVar

from .base import Tool

DATA_DIR = Path(
    os.getenv("CS_DATA_DIR", Path(__file__).resolve().parents[2] / "data" / "cs")
)


def _read_json(name: str):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _front_matter(text: str) -> tuple[dict, str]:
    """拆出 KB 的 front matter 和正文。"""
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) != 3:
        return {}, text
    meta = {}
    for line in parts[1].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, parts[2].lstrip("\n")


def _keyword_hits(query: str, top_k: int) -> list[dict]:
    kb_dir = DATA_DIR / "kb"
    if not kb_dir.exists():
        return []

    qchars = {ch for ch in query if not ch.isspace()}
    scored = []
    for md in sorted(kb_dir.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        meta, body = _front_matter(text)
        title = meta.get("title", md.stem)
        score = len(qchars & set(body))
        if title:
            score += 2 * len(qchars & set(title))
        if score:
            scored.append((score, md.stem, title, body, meta))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [
        {
            "chunk_id": f"KB#{doc_id}-0",
            "text": body[:600],
            "score": score,
            "source": meta.get("source", ""),
            "effective_date": meta.get("effective_date", ""),
        }
        for score, doc_id, title, body, meta in scored[:top_k]
    ]


class QueryProductTool(Tool):
    name = "query_product"
    permission_level = "read"
    side_effect = False
    read_only = True
    timeout_s = 10.0
    description = (
        "按 SKU 或商品名关键词查询商品价格、库存和属性。"
        "价格和库存必须以本工具结果为准，不要编造。"
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "SKU 或商品名关键词，例如 X1 或 降噪",
            },
        },
        "required": ["query"],
    }

    def execute(self, query: str) -> str:
        q = query.strip().lower()
        if not q:
            return "请提供商品名或 SKU。"
        products = _read_json("products.json")

        # 精确 SKU / 名称优先，避免 "X1" 命中 "X10"。
        exact = [
            p
            for p in products
            if p["sku"].lower() == q or p["name"].lower() == q
        ]
        if exact:
            return json.dumps(exact[:5], ensure_ascii=False)

        hits = [
            p
            for p in products
            if q in p["sku"].lower() or q in p["name"].lower()
        ]
        if not hits:
            return (
                f"未找到商品：{query}。不要编造价格，"
                "请让客户提供更准确的名字或转人工。"
            )
        return json.dumps(hits[:5], ensure_ascii=False)


class QueryOrderTool(Tool):
    name = "query_order"
    permission_level = "read"
    side_effect = False
    read_only = True
    timeout_s = 10.0
    description = (
        "按订单号查询订单状态、物流、是否可退换。"
        "如果提供 customer_id，会校验订单归属；订单状态必须以本工具结果为准。"
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "订单号，例如 A1001",
            },
            "customer_id": {
                "type": "string",
                "description": "当前客户 ID，例如 C001；用于防止跨客户查询",
            },
        },
        "required": ["order_id"],
    }

    def execute(self, order_id: str, customer_id: str | None = None) -> str:
        orders = {o["order_id"].upper(): o for o in _read_json("orders.json")}
        order = orders.get(order_id.strip().upper())
        if order is None:
            return f"未找到订单：{order_id}。请让客户核对订单号，或转人工。"
        if customer_id and order["customer_id"].upper() != customer_id.strip().upper():
            return (
                "订单不属于当前客户，已拒绝查询。"
                "不要向客户透露订单信息，必要时转人工。"
            )
        return json.dumps(order, ensure_ascii=False)


class SearchKBTool(Tool):
    name = "search_kb"
    permission_level = "read"
    side_effect = False
    read_only = True
    timeout_s = 30.0
    description = (
        "检索客服知识库（退换货、物流、发票、保修、价保、隐私、转人工）。"
        "政策类问题必须先调用；回答必须引用返回的 doc_id。"
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "检索问题或关键词",
            },
            "top_k": {
                "type": "integer",
                "description": "返回条数，默认 3",
            },
        },
        "required": ["query"],
    }

    def execute(self, query: str, top_k: int = 3) -> str:
        backend = os.getenv("CS_KB_BACKEND", "vector").lower()
        if backend == "keyword":
            hits = _keyword_hits(query, max(1, top_k))
            if not hits:
                return "知识库没有相关内容。请转人工，不要编造政策。"
            return json.dumps(hits, ensure_ascii=False)

        from ..rag.store import get_default_store

        min_score = float(os.getenv("CS_KB_MIN_SCORE", "0.45"))

        try:
            store = get_default_store()
            hits = store.search_text(query, top_k=max(1, top_k))
        except Exception as exc:
            print(f"[search_kb] {type(exc).__name__}: {exc}", flush=True)
            return f"知识库检索失败：{exc}。请转人工，不要编造政策。"

        hits = [h for h in hits if h.get("score", 0.0) >= min_score]
        if not hits:
            return "知识库没有相关内容。请转人工，不要编造政策。"

        payload = [
            {
                "chunk_id": h["chunk_id"],
                "text": h["text"][:600],
                "score": round(h["score"], 4),
                "source": h.get("source", ""),
                "effective_date": h.get("effective_date", ""),
            }
            for h in hits
        ]
        return json.dumps(payload, ensure_ascii=False)


ESCALATE_IDEMPOTENCY_SECONDS = 300.0
_ESCALATE_LOCK = threading.Lock()


class EscalateTool(Tool):
    name = "escalate"
    permission_level = "write"
    requires_confirmation = True
    side_effect = True
    read_only = False
    timeout_s = 10.0
    description = (
        "创建人工工单并转人工。无法确认政策、客户情绪激动、"
        "涉及跨客户信息或信息不足时使用。"
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "description": "转人工原因"},
            "summary": {"type": "string", "description": "给人工客服的摘要"},
            "customer_id": {"type": "string", "description": "当前客户 ID，可选"},
        },
        "required": ["reason", "summary"],
    }

    def execute(
        self,
        reason: str,
        summary: str,
        customer_id: str | None = None,
    ) -> str:
        path = DATA_DIR / "tickets.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()

        # 同一客户、同一原因、同一摘要的重复调用在短窗口内只建一个工单。
        # 这不是业务去重，而是防止模型/重试把一次转人工写成多张工单。
        with _ESCALATE_LOCK:
            existing = self._find_recent_duplicate(
                path, customer_id, reason, summary, now
            )
            if existing is not None:
                return (
                    f"已存在工单 {existing['ticket_id']}（重复转人工已合并），"
                    "请告知客户人工客服会尽快联系。"
                )

            ticket = {
                "ticket_id": f"T{uuid.uuid4().hex[:8]}",
                "customer_id": customer_id,
                "reason": reason,
                "summary": summary,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "created_ts": now,
            }
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ticket, ensure_ascii=False) + "\n")
        return f"已创建工单 {ticket['ticket_id']}，请告知客户人工客服会尽快联系。"

    @staticmethod
    def _find_recent_duplicate(
        path: Path,
        customer_id: str | None,
        reason: str,
        summary: str,
        now: float,
    ) -> dict | None:
        if not path.exists():
            return None
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return None
        for line in reversed(lines[-200:]):
            try:
                ticket = json.loads(line)
            except (TypeError, ValueError):
                continue
            if (
                ticket.get("customer_id") != customer_id
                or ticket.get("reason") != reason
                or ticket.get("summary") != summary
            ):
                continue
            created = ticket.get("created_ts")
            if created is None:
                try:
                    created = time.mktime(
                        time.strptime(ticket.get("created_at", ""), "%Y-%m-%d %H:%M:%S")
                    )
                except (TypeError, ValueError, OverflowError):
                    continue
            if 0 <= now - float(created) <= ESCALATE_IDEMPOTENCY_SECONDS:
                return ticket
        return None


CS_TOOLS = [
    QueryProductTool(),
    QueryOrderTool(),
    SearchKBTool(),
    EscalateTool(),
]