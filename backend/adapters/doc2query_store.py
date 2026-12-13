"""doc2query 入库扩展：包装 VectorStore 端口，写入前展开伪问题。

装饰器模式：实现 VectorStore 端口，因此可在 composition 层直接替换
MilvusVectorStore，对 RetrievalService / CollectionService 完全透明。
检索链路零改动——伪问题块的 chunk_id 与原块一致，命中后自然映射。
"""

from __future__ import annotations

from typing import Any

from backend.domain.models import Chunk, SearchHit
from backend.domain.ports import PseudoQueryExpander, VectorStore


class PseudoQueryExpandingStore:
    """对 VectorStore 的装饰器：add 前调用 expander 展开伪问题。"""

    def __init__(self, base: VectorStore, expander: PseudoQueryExpander) -> None:
        self.base = base
        self.expander = expander

    def add(self, chunks: list[Chunk], *, namespace: str) -> None:
        expanded = self.expander.expand(chunks)
        self.base.add(expanded, namespace=namespace)

    def search(
        self,
        query: str,
        *,
        namespace: str,
        top_k: int,
        filter_expression: str | None = None,
    ) -> list[SearchHit]:
        # 检索零改动：伪问题块与原块共享 chunk_id，命中后映射自然正确。
        return self.base.search(
            query,
            namespace=namespace,
            top_k=top_k,
            filter_expression=filter_expression,
        )

    def info(self, namespace: str) -> dict[str, Any]:
        return self.base.info(namespace)

    def clear(self, namespace: str) -> bool:
        return self.base.clear(namespace)
