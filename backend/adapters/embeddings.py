"""按配置构造并验证 Embedding 提供方。

从原 VectorDatabaseManager._init_embeddings 抽出：只负责构造本地推理服务的
Embedding 客户端与启动校验，不持有连接状态，也不触碰 Milvus。模型名由配置
提供，可换成任意已拉取的模型；失败一律显式抛错，不静默回退到外网模型。
"""

from __future__ import annotations

import logging
from typing import Any

from backend.adapters.ollama_embeddings import OllamaEmbeddings
from backend.config import MilvusSettings

logger = logging.getLogger(__name__)


def build_embeddings(settings: MilvusSettings) -> Any:
    """返回已验证可用的 embeddings；验证失败直接抛错。"""
    if settings.embedding_provider == "ollama":
        embeddings = OllamaEmbeddings(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
        )
        try:
            vector = embeddings.embed_query("test")
        except Exception as exc:
            raise RuntimeError(
                f"本地 ollama Embedding 不可用（{settings.ollama_base_url}, "
                f"{settings.ollama_model}）；请确认 ollama 服务已启动且模型已拉取"
            ) from exc
        logger.info(
            "本地 ollama Embedding 已验证: %s (%d 维)",
            settings.ollama_model,
            len(vector),
        )
        return embeddings

    raise ValueError(
        f"不支持的 EMBEDDING_PROVIDER: {settings.embedding_provider!r}；"
        "当前仅支持本地推理服务（ollama）"
    )
