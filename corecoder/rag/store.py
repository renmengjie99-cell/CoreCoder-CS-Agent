"""SQLite + numpy 的极简向量库；接口留好后可换 Zilliz。"""

import json
import os
import sqlite3
import threading
from pathlib import Path

import numpy as np

from .embed import get_embedder

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "cs" / "kb.db"


def chunk_text(text: str, size: int = 400, overlap: int = 50):
    text = text.strip()
    overlap = min(overlap, max(0, size - 1))
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += size - overlap
    return [c.strip() for c in chunks if c.strip()]


class LocalVectorStore:
    def __init__(self, db_path=None, embedder=None):
        self.path = Path(db_path or os.getenv("CS_KB_DB", DEFAULT_DB))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                doc_id TEXT,
                chunk_idx INTEGER,
                title TEXT,
                text TEXT,
                embedding TEXT,
                PRIMARY KEY (doc_id, chunk_idx)
            )
            """
        )
        self.conn.commit()
        self.embedder = embedder or get_embedder()

    def add_document(self, doc_id: str, title: str, text: str, size: int = 400, overlap: int = 50):
        chunks = chunk_text(text, size=size, overlap=overlap)
        vecs = self.embedder.embed(chunks)
        for i, (chunk, vec) in enumerate(zip(chunks, vecs)):
            self.conn.execute(
                "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?)",
                (doc_id, i, title, chunk, json.dumps(vec)),
            )
        self.conn.commit()
        return len(chunks)

    def search_text(self, query: str, top_k: int = 3):
        qv = np.asarray(self.embedder.embed([query])[0], dtype=np.float32)
        scored = []
        for row in self.conn.execute("SELECT * FROM chunks"):
            v = np.asarray(json.loads(row["embedding"]), dtype=np.float32)
            denom = float(np.linalg.norm(qv) * np.linalg.norm(v)) or 1.0
            scored.append((float(np.dot(qv, v) / denom), row))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "doc_id": r["doc_id"],
                "title": r["title"],
                "text": r["text"],
                "score": s,
            }
            for s, r in scored[:top_k]
        ]


_thread_local = threading.local()


def get_default_store() -> LocalVectorStore:
    store = getattr(_thread_local, "store", None)
    if store is None:
        store = LocalVectorStore()
        _thread_local.store = store
    return store