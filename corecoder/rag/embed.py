"""Embedding 适配：离线用 hash，真实实验用 DashScope。"""

import hashlib
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

# 让 build_index.py 这种独立脚本也能读到 .env
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)


class HashEmbedder:
    """字符哈希向量，仅用于离线单测，不代表真实语义。"""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts):
        out = []
        for text in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for ch in text:
                h = int(hashlib.md5(ch.encode("utf-8")).hexdigest(), 16)
                v[h % self.dim] += 1.0
            n = float(np.linalg.norm(v)) or 1.0
            out.append((v / n).tolist())
        return out


class OpenAICompatEmbedder:
    """走 OpenAI 兼容接口的 embedding，默认 DashScope text-embedding-v4。"""

    def __init__(
        self,
        model="text-embedding-v4",
        api_key=None,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    ):
        from openai import OpenAI

        self.client = OpenAI(
            api_key=api_key or os.getenv("DASHSCOPE_API_KEY"),
            base_url=base_url,
        )
        self.model = model

    def embed(self, texts):
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]


def cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    return float(np.dot(a, b) / denom)


def get_embedder():
    backend = os.getenv("CS_EMBED_BACKEND", "hash").lower()
    if backend == "dashscope":
        if not os.getenv("DASHSCOPE_API_KEY"):
            raise RuntimeError("CS_EMBED_BACKEND=dashscope，但缺少 DASHSCOPE_API_KEY")
        return OpenAICompatEmbedder()
    return HashEmbedder()