"""本地 ollama Embedding 适配器。

实现 LangChain Embeddings 接口，供主链路（VectorDatabaseManager）与评测后端复用。
走本机 ollama HTTP API，不需要外网、API Key 或 torch。
"""

from __future__ import annotations

import json
import urllib.request
from typing import Iterator

from langchain_core.embeddings import Embeddings


class OllamaEmbeddings(Embeddings):
    """调用本地 ollama /api/embed 的 Embeddings 实现。"""

    def __init__(
        self,
        model: str = "qwen3-embedding:0.6b",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.url = f"{base_url.rstrip('/')}/api/embed"
        self.timeout = timeout

    def _embed(self, texts: list[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        request = urllib.request.Request(
            self.url, data=payload, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        vectors = body.get("embeddings") or []
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"ollama 返回 {len(vectors)} 个向量，期望 {len(texts)} 个"
            )
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def embed_documents_stream(self, texts: list[str]) -> Iterator[list[float]]:
        yield from self._embed(texts)
