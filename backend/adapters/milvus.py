"""Milvus 连接与集合读写网关：只管向量库，不做文档处理。

从原 VectorDatabaseManager 抽出连接参数、Embedding 校验、按集合隔离的
store 缓存与读写方法。文档加载/切分已移到 adapters/documents.py。
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_milvus import Milvus
from pymilvus import Collection, connections, utility

from backend.adapters.embeddings import build_embeddings
from backend.config import MilvusSettings

logger = logging.getLogger(__name__)

MILVUS_INDEX_PARAMS = {
    "metric_type": "COSINE",
    "index_type": "HNSW",
    "params": {"M": 16, "efConstruction": 200},
}

# 集合统计失败时对外只给固定文案，不回显上游异常（可能含 Milvus 地址或本地路径）。
COLLECTION_STATS_ERROR = "集合统计暂时不可用"


class MilvusGateway:
    """Milvus 集合的单一入口；一个实例可服务多个 namespace。"""

    def __init__(
        self,
        settings: MilvusSettings,
        *,
        embeddings: Any = None,
        connect: bool = True,
    ):
        self.settings = settings
        # 测试可注入 fake embeddings 并跳过连接，无需 monkeypatch 类方法。
        self.embeddings = embeddings if embeddings is not None else build_embeddings(settings)
        self._stores: Dict[str, Any] = {}
        self._stores_lock = threading.Lock()
        if connect:
            self.connect()

    @property
    def connection_args(self) -> Dict[str, Any]:
        """传给 langchain_milvus 的连接参数：uri 优先，否则 host/port。"""
        if self.settings.milvus_uri:
            return {"uri": self.settings.milvus_uri}
        return {
            "host": self.settings.milvus_host,
            "port": self.settings.milvus_port,
        }

    def connect(self) -> None:
        """连接 Milvus；配置了 MILVUS_DB_PATH 时连接 milvus-lite 本地库。"""
        try:
            if self.settings.milvus_uri:
                logger.info("Connecting to Milvus Lite: uri=%s", self.settings.milvus_uri)
                connections.connect("default", uri=self.settings.milvus_uri)
                logger.info("成功连接到 Milvus Lite: %s", self.settings.milvus_uri)
                return
            logger.info(
                "Connecting to Milvus: host=%s, port=%s",
                self.settings.milvus_host,
                self.settings.milvus_port,
            )
            connections.connect(
                "default",
                host=self.settings.milvus_host,
                port=self.settings.milvus_port,
            )
            logger.info(
                "成功连接到Milvus: %s:%s",
                self.settings.milvus_host,
                self.settings.milvus_port,
            )
        except Exception as e:
            logger.error("连接Milvus失败: %s", e)
            raise

    # --- store 缓存 ---------------------------------------------------------

    def cached_store(self, collection_name: str) -> Any | None:
        """只读查询已缓存的 store，供调用方与测试确认状态。"""
        with self._stores_lock:
            return self._stores.get(collection_name)

    def set_store(self, collection_name: str, store: Any | None) -> None:
        """注册/替换指定集合的 store；传 None 表示清除缓存。"""
        with self._stores_lock:
            if store is None:
                self._stores.pop(collection_name, None)
            else:
                self._stores[collection_name] = store

    def _get_store(
        self,
        collection_name: str,
        *,
        create: bool = False,
        documents=None,
    ):
        """读取指定集合的 store；仅在持锁时创建，避免并发覆写共享状态。"""
        with self._stores_lock:
            store = self._stores.get(collection_name)
            if store is not None or not create:
                return store

            if utility.has_collection(collection_name):
                logger.info("加载现有集合: %s", collection_name)
                store = Milvus(
                    embedding_function=self.embeddings,
                    collection_name=collection_name,
                    connection_args=self.connection_args,
                )
            else:
                store = Milvus.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    collection_name=collection_name,
                    connection_args=self.connection_args,
                    index_params=MILVUS_INDEX_PARAMS,
                    drop_old=False,
                )
                logger.info("成功创建集合 '%s'", collection_name)
            self._stores[collection_name] = store
            return store

    # --- 读写 ---------------------------------------------------------------

    def add_documents(
        self,
        documents: List[Document],
        collection_name: Optional[str] = None,
    ) -> None:
        """将文档写入指定集合；集合不存在时按当前 schema 创建。"""
        if not documents:
            logger.warning("没有文档需要添加")
            return

        target_collection = collection_name or self.settings.collection_name

        try:
            # 每个集合使用独立的 store：新建集合时 from_documents 已完成插入，
            # 已缓存的 store 只做追加。
            store = self._get_store(target_collection)
            if store is None:
                self._get_store(target_collection, create=True, documents=documents)
                logger.info(
                    "成功创建集合 '%s' 并插入 %d 条文档",
                    target_collection,
                    len(documents),
                )
            else:
                store.add_documents(documents)
                logger.info(
                    "成功向集合 '%s' 追加 %d 条文档",
                    target_collection,
                    len(documents),
                )
        except Exception:
            logger.exception("向集合 '%s' 添加文档失败", target_collection)
            raise

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        filter_expression: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> List[Tuple[Document, float]]:
        """相似性搜索，返回 (文档, 相似度分数) 列表。"""
        target_collection = collection_name or self.settings.collection_name

        store = self._get_store(target_collection)
        if store is None and utility.has_collection(target_collection):
            try:
                store = self._get_store(target_collection, create=True)
                logger.info("加载集合用于搜索: %s", target_collection)
            except Exception as e:
                logger.error("加载Milvus集合失败: %s", e)
                return []
        if store is None:
            logger.warning("向量数据库未初始化: %s", target_collection)
            return []

        try:
            results = store.similarity_search_with_score(
                query=query,
                k=k,
                expr=filter_expression,
            )
            logger.info("搜索查询: '%s', 返回 %d 个结果", query, len(results))
            return results
        except Exception:
            logger.exception("搜索失败: %s", target_collection)
            raise

    def info(self, collection_name: Optional[str] = None) -> Dict[str, Any]:
        """获取集合信息；统计失败只回固定文案，不泄漏上游异常。"""
        target_collection = collection_name or self.settings.collection_name

        store = self._get_store(target_collection)
        info = {
            "milvus_host": self.settings.milvus_host,
            "milvus_port": self.settings.milvus_port,
            "collection_name": target_collection,
            "is_initialized": store is not None,
        }

        try:
            if utility.has_collection(target_collection):
                col = Collection(target_collection)
                col.flush()
                info["document_count"] = col.num_entities
                if store is None:
                    self._get_store(target_collection, create=True)
                    info["is_initialized"] = True
            else:
                info["document_count"] = 0
        except Exception as e:
            logger.error("获取Milvus集合信息失败: %s", e)
            info["error"] = COLLECTION_STATS_ERROR

        return info

    def clear(self, collection_name: Optional[str] = None) -> bool:
        """删除指定集合（含数据与索引配置）；下次上传会按当前 schema 重建。"""
        target_collection = collection_name or self.settings.collection_name

        try:
            if not utility.has_collection(target_collection):
                return False

            utility.drop_collection(target_collection)
            self.set_store(target_collection, None)
            logger.info("Milvus集合 '%s' 已被删除", target_collection)
            return True
        except Exception:
            logger.exception("删除Milvus集合失败: %s", target_collection)
            raise
