"""Day 18: 长期记忆 store。

设计原则：
- 只存稳定事实；订单状态、价格、库存这类可重建信息不进入长期记忆。
- 每条事实必须带 customer_id / provenance / confidence / expires_at。
- 检索在 store 层强制按 customer_id 过滤，不依赖 prompt 约束。
- created_ts 用 epoch float，避免字符串排序错误。
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from ..rag.embed import cosine, get_embedder

DEFAULT_DB = Path("data/cs/memory.db")
DEDUPE_THRESHOLD = 0.92

# 0.65 * 相似度 + 0.2 * 新近度 + 0.15 * 类型先验
KIND_PRIOR = {
    "identity": 1.0,
    "preference": 1.0,
    "issue": 0.9,
    "commitment": 0.8,
    "order_state": 0.5,
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    "key" TEXT NOT NULL,
    "value" TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding TEXT NOT NULL,
    provenance TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.8,
    status TEXT NOT NULL DEFAULT 'active',
    created_ts REAL NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_facts_customer_status
    ON facts(customer_id, status);
CREATE INDEX IF NOT EXISTS idx_facts_customer_kind
    ON facts(customer_id, kind);
"""


class MemoryStore:
    def __init__(self, path: str | Path | None = None, embedder=None):
        self.path = Path(path or os.getenv("CS_MEMORY_DB", str(DEFAULT_DB)))
        self.embedder = embedder or get_embedder()
        self._init_db()

    @contextmanager
    def _db(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._db() as conn:
            conn.executescript(_SCHEMA)

    # ---------- 写入 ----------

    def add_fact(
        self,
        customer_id: str,
        kind: str,
        key: str,
        value: str,
        *,
        text: str | None = None,
        provenance: str = "",
        source: str | None = None,
        confidence: float = 0.8,
        expires_at: str | None = None,
    ) -> int:
        """写入一条事实；相似度 >= 0.92 视为重复，返回已有 id。"""
        customer_id = str(customer_id or "").strip()
        kind = str(kind or "").strip().lower()
        key = str(key or "").strip()
        value = str(value or "").strip()
        if not customer_id:
            raise ValueError("customer_id 不能为空")
        if not kind or not key or not value:
            raise ValueError("kind / key / value 不能为空")

        provenance = str(provenance or source or "").strip()
        confidence = 0.8 if confidence is None else float(confidence)
        expires_at = str(expires_at) if expires_at else None
        text = str(text or f"{key}：{value}").strip()

        embedding = [float(x) for x in self.embedder.embed([text])[0]]
        now = time.time()
        created_at = datetime.fromtimestamp(now, tz=timezone.utc).isoformat(timespec="seconds")

        with self._db() as conn:
            rows = conn.execute(
                """
                SELECT id, embedding, provenance, confidence, expires_at
                FROM facts
                WHERE customer_id=? AND status='active'
                """,
                (customer_id,),
            ).fetchall()

            for row in rows:
                if self._is_expired(row["expires_at"], now):
                    continue
                old = self._parse_embedding(row["embedding"])
                if old and cosine(embedding, old) >= DEDUPE_THRESHOLD:
                    # 保留旧时间，补充来源和更高的置信度
                    new_provenance = provenance or row["provenance"]
                    new_confidence = max(float(row["confidence"] or 0.0), confidence)
                    conn.execute(
                        "UPDATE facts SET provenance=?, confidence=? WHERE id=?",
                        (new_provenance, new_confidence, row["id"]),
                    )
                    return int(row["id"])

            cur = conn.execute(
                """
                INSERT INTO facts
                    (customer_id, kind, "key", "value", text, embedding,
                     provenance, confidence, status, created_ts, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                """,
                (
                    customer_id,
                    kind,
                    key,
                    value,
                    text,
                    json.dumps(embedding, ensure_ascii=False),
                    provenance,
                    confidence,
                    now,
                    created_at,
                    expires_at,
                ),
            )
            return int(cur.lastrowid)

    def add(self, customer_id: str, kind: str, key: str, value: str, **kwargs) -> int:
        """add_fact 的短别名，兼容 28 天计划的写法。"""
        return self.add_fact(customer_id, kind, key, value, **kwargs)

    # ---------- 读取 ----------

    def retrieve_facts(
        self,
        customer_id: str,
        query: str = "",
        top_k: int = 3,
        now: float | None = None,
    ) -> list[dict]:
        """按 0.65 相似度 + 0.2 新近度 + 0.15 类型先验排序。"""
        customer_id = str(customer_id or "").strip()
        query = str(query or "").strip()
        top_k = max(0, int(top_k))
        if not customer_id or top_k == 0:
            return []

        now_ts = time.time() if now is None else float(now)
        qemb = None
        if query:
            qemb = [float(x) for x in self.embedder.embed([query])[0]]

        with self._db() as conn:
            rows = conn.execute(
                "SELECT * FROM facts WHERE customer_id=? AND status='active'",
                (customer_id,),
            ).fetchall()

        scored = []
        for row in rows:
            if self._is_expired(row["expires_at"], now_ts):
                continue

            emb = self._parse_embedding(row["embedding"])
            sim = cosine(qemb, emb) if qemb is not None and emb else 0.0
            age_days = max(0.0, (now_ts - float(row["created_ts"])) / 86400.0)
            recency = 1.0 / (1.0 + age_days / 30.0)
            prior = KIND_PRIOR.get(row["kind"], 0.5)
            score = 0.65 * sim + 0.20 * recency + 0.15 * prior
            scored.append((score, sim, recency, prior, row))

        scored.sort(key=lambda item: (item[0], float(item[4]["created_ts"])), reverse=True)

        out = []
        for score, sim, recency, prior, row in scored[:top_k]:
            out.append(
                self._row_to_fact(
                    row,
                    score=round(score, 4),
                    similarity=round(sim, 4),
                    recency=round(recency, 4),
                    kind_prior=prior,
                )
            )
        return out

    def retrieve(self, customer_id: str, query: str = "", top_k: int = 3, **kwargs) -> list[dict]:
        """retrieve_facts 的短别名。"""
        return self.retrieve_facts(customer_id, query, top_k=top_k, **kwargs)

    def inspect(self, customer_id: str, include_retracted: bool = False) -> list[dict]:
        """调试用：查看某个客户的事实，默认只看 active。"""
        customer_id = str(customer_id or "").strip()
        if not customer_id:
            return []
        sql = "SELECT * FROM facts WHERE customer_id=?"
        params: list = [customer_id]
        if not include_retracted:
            sql += " AND status='active'"
        sql += " ORDER BY created_ts DESC"
        with self._db() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_fact(row) for row in rows]

    # ---------- 渲染与撤回 ----------

    def render_for_prompt(
        self,
        customer_id: str,
        query: str = "",
        top_k: int = 5,
        facts: list[dict] | None = None,
    ) -> str:
        """渲染成可注入 system prompt 的文本，格式 [KIND|PROVENANCE|日期]。"""
        facts = self.retrieve_facts(customer_id, query, top_k=top_k) if facts is None else facts
        if not facts:
            return ""

        lines = ["# 长期记忆（仅当前客户；格式 [KIND|PROVENANCE|日期]）"]
        for fact in facts:
            kind = str(fact.get("kind") or "fact").upper()
            provenance = str(fact.get("provenance") or "unknown").replace("\n", " ")
            date = str(fact.get("created_at") or "")[:10]
            text = " ".join(str(fact.get("text") or fact.get("value") or "").split())
            if text:
                lines.append(f"- [{kind}|{provenance}|{date}] {text}")
        return "\n".join(lines)

    def render_facts(self, customer_id: str, query: str = "", top_k: int = 5, **kwargs) -> str:
        """render_for_prompt 的别名。"""
        return self.render_for_prompt(customer_id, query, top_k=top_k, **kwargs)

    def retract(self, fact_id: int, customer_id: str) -> bool:
        """撤回一条记忆；必须同时匹配 customer_id，防止跨客户撤回。"""
        with self._db() as conn:
            cur = conn.execute(
                """
                UPDATE facts
                SET status='retracted'
                WHERE id=? AND customer_id=? AND status='active'
                """,
                (int(fact_id), customer_id),
            )
            return cur.rowcount > 0

    def supersede(self, old_id: int, new_id: int, customer_id: str) -> bool:
        """加餐：把旧事实标记为 superseded，为迁移/覆盖留接口。"""
        if int(old_id) == int(new_id):
            return False
        with self._db() as conn:
            exists = conn.execute(
                "SELECT 1 FROM facts WHERE id=? AND customer_id=?",
                (int(new_id), customer_id),
            ).fetchone()
            if not exists:
                return False
            cur = conn.execute(
                """
                UPDATE facts
                SET status='superseded'
                WHERE id=? AND customer_id=? AND status='active'
                """,
                (int(old_id), customer_id),
            )
            return cur.rowcount > 0

    def observe(
        self,
        customer_id: str,
        user_text: str,
        reply: str,
        llm=None,
        source_turn: str | None = None,
    ) -> list:
        """Day 19: 抽取候选事实并写入；抽取失败不影响主对话。"""
        if llm is None:
            return []

        from .extract import extract_facts

        facts = extract_facts(
            llm,
            user_text,
            reply,
            source_turn=source_turn or "conversation",
        )

        ids = []
        for fact in facts:
            try:
                ids.append(
                    self.add_fact(
                        customer_id,
                        fact["kind"],
                        fact["key"],
                        fact["value"],
                        provenance=fact.get("source_turn") or source_turn or "conversation",
                        confidence=fact.get("confidence", 0.6),
                        expires_at=fact.get("expires_at"),
                    )
                )
            except (KeyError, TypeError, ValueError):
                # 单条坏事实不能拖垮整次会话
                continue
        return ids

    # ---------- 内部工具 ----------

    @staticmethod
    def _parse_embedding(raw: str | None) -> list[float]:
        if not raw:
            return []
        try:
            value = json.loads(raw)
            return [float(x) for x in value]
        except (TypeError, ValueError, json.JSONDecodeError):
            return []

    @staticmethod
    def _is_expired(expires_at: str | None, now_ts: float) -> bool:
        if not expires_at:
            return False
        try:
            text = str(expires_at).strip()
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp() <= now_ts
        except ValueError:
            return False

    @staticmethod
    def _row_to_fact(row: sqlite3.Row, **extra) -> dict:
        fact = {key: row[key] for key in row.keys() if key != "embedding"}
        # source 是 provenance 的兼容别名，方便 Harness 文档里的字段叫法
        fact["source"] = fact.get("provenance", "")
        fact.update(extra)
        return fact
