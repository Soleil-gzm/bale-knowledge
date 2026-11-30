"""独立于 Web 和向量 SDK 的检索应用服务。"""

import asyncio
import logging
import re
from typing import Any

from backend.domain.constants import DEFAULT_TOP_K, MAX_TOP_K, MIN_TOP_K
from backend.domain.models import SearchHit
from backend.domain.ports import VectorStore

logger = logging.getLogger(__name__)

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# 三个 k 常量从领域层导出，保持既有导入路径
# （api_integration / mcp_server / composition / tests 仍从本模块导入）。
# 默认不额外截断：候选数已由 MAX_TOP_K 约束，只有显式调小 max_results 时才生效。
DEFAULT_MAX_RESULTS = MAX_TOP_K
DEFAULT_SIMILARITY_THRESHOLD = 0.5


def validate_top_k(value: Any) -> int:
    """校验外部传入的 ``top_k``；非法值抛 ``ValueError``。

    布尔值不算整数，避免 ``True`` 被当作 ``k=1`` 静默放行。
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("k 必须是整数")
    if not MIN_TOP_K <= value <= MAX_TOP_K:
        raise ValueError(f"k 必须在 {MIN_TOP_K} 到 {MAX_TOP_K} 之间")
    return value


def filters_to_expression(filters: dict[str, Any] | None) -> str | None:
    """把等值 filters 翻译为 Milvus 表达式；字段与值做白名单和转义。

    仅支持标量等值匹配，与 FakeRetriever 的语义一致。不支持的字段类型
    直接拒绝，避免把不受信输入拼成任意表达式。
    """
    if not filters:
        return None

    clauses = []
    for key, value in filters.items():
        if not isinstance(key, str) or not _IDENTIFIER.fullmatch(key):
            raise ValueError(f"非法过滤字段: {key!r}")
        if isinstance(value, bool):
            literal = "true" if value else "false"
        elif isinstance(value, (int, float)):
            literal = str(value)
        elif isinstance(value, str):
            escaped = value.replace("\\", "\\\\").replace('"', '\\"')
            literal = f'"{escaped}"'
        else:
            raise ValueError(f"过滤字段 {key!r} 的类型不受支持: {type(value).__name__}")
        clauses.append(f"{key} == {literal}")
    return " and ".join(clauses)


class RetrievalService:
    def __init__(
        self,
        store: VectorStore,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        max_results: int = DEFAULT_MAX_RESULTS,
    ):
        self.store = store
        self.similarity_threshold = similarity_threshold
        self.max_results = max_results

    def search_sync(
        self,
        query: str,
        *,
        namespace: str,
        filters: dict[str, Any] | None = None,
        top_k: int = DEFAULT_TOP_K,
        filter_expression: str | None = None,
    ) -> list[SearchHit]:
        """同步检索；结构化 filters 被翻译为 Milvus 过滤表达式。"""
        translated = filters_to_expression(filters)
        if translated:
            expression = (
                f"({filter_expression}) and ({translated})"
                if filter_expression
                else translated
            )
        else:
            expression = filter_expression

        try:
            results = self.store.search(
                query,
                namespace=namespace,
                top_k=top_k,
                filter_expression=expression,
            )
            hits = [hit for hit in results if hit.score >= self.similarity_threshold]
            hits = hits[: self.max_results]
            logger.info(
                "在命名空间 '%s' 中检索查询: '%s', 返回 %d 个结果",
                namespace,
                query,
                len(hits),
            )
            return hits
        except Exception:
            logger.exception("在命名空间 '%s' 中检索失败", namespace)
            raise

    async def search(
        self,
        query: str,
        *,
        namespace: str,
        filters: dict[str, Any] | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[SearchHit]:
        """将同步向量调用卸载到线程，提供 Bale Retriever 契约。"""
        return await asyncio.to_thread(
            self.search_sync,
            query,
            namespace=namespace,
            filters=filters,
            top_k=top_k,
        )
