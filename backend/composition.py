"""具体外部依赖与应用服务的唯一组装点。"""

import logging
import os
from dataclasses import dataclass

from .adapters.doc2query_store import PseudoQueryExpandingStore
from .adapters.documents import LangChainDocumentProcessor
from .adapters.milvus import MilvusGateway
from .adapters.openai_generator import OpenAICompatibleGenerator
from .adapters.pseudo_query import OllamaPseudoQueryGenerator
from .config import MilvusSettings
from .domain.ports import VectorStore
from .services.collections import CollectionService
from .services.generation import GenerationService
from .services.ingestion import IngestionService
from .services.ingestion_worker import IngestionWorker
from .services.retrieval import (
    DEFAULT_MAX_RESULTS,
    DEFAULT_SIMILARITY_THRESHOLD,
    RetrievalService,
)
from .stores.documents import MetadataStore
from .stores.vector import MilvusVectorStore

logger = logging.getLogger(__name__)


def similarity_threshold_from_env() -> float:
    """读取相似度阈值；非法值回退默认值，避免启动即崩或静默全过滤。"""
    raw = os.getenv("SIMILARITY_THRESHOLD")
    if raw is None or not raw.strip():
        return DEFAULT_SIMILARITY_THRESHOLD
    try:
        value = float(raw)
    except ValueError:
        logger.warning("SIMILARITY_THRESHOLD=%r 不是数值，回退 %.2f", raw, DEFAULT_SIMILARITY_THRESHOLD)
        return DEFAULT_SIMILARITY_THRESHOLD
    if not 0.0 <= value <= 1.0:
        logger.warning("SIMILARITY_THRESHOLD=%r 超出 [0,1]，回退 %.2f", raw, DEFAULT_SIMILARITY_THRESHOLD)
        return DEFAULT_SIMILARITY_THRESHOLD
    return value


def abstain_min_score_from_env() -> float | None:
    """读取检索层拒答的 top1 分数底线；未配置返回 None，保持原有行为。"""
    raw = os.getenv("ABSTAIN_MIN_SCORE")
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        logger.warning("ABSTAIN_MIN_SCORE=%r 不是数值，按未配置处理", raw)
        return None
    if not 0.0 <= value <= 1.0:
        logger.warning("ABSTAIN_MIN_SCORE=%r 超出 [0,1]，按未配置处理", raw)
        return None
    return value


@dataclass(frozen=True, slots=True)
class ServiceContainer:
    ingestion: IngestionService
    retrieval: RetrievalService
    generation: GenerationService
    collections: CollectionService
    metadata: MetadataStore
    worker: IngestionWorker


def create_services(
    milvus_host: str | None = None,
    milvus_port: str | None = None,
    milvus_uri: str | None = None,
) -> ServiceContainer:
    # 配置只在这里读一次；文档链与向量链各自持有自己需要的组件，互不依赖。
    settings = MilvusSettings.from_env(
        milvus_host=milvus_host,
        milvus_port=milvus_port,
        milvus_uri=milvus_uri,
    )
    if not settings.llm_base_url or not settings.llm_model:
        logger.warning(
            "生成端点未配置（LLM_BASE_URL / LLM_MODEL 为空）：/search 纯检索可用，"
            "/query 将返回 generation_failed；请按实际推理服务填写这两项与 LLM_API_KEY。"
        )
    processor = LangChainDocumentProcessor(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    gateway = MilvusGateway(settings)
    store: VectorStore = MilvusVectorStore(gateway)

    # doc2query 可选包装：未启用时 store 不变，生产行为零变化。
    # 启用时入库前为每个块生成伪问题写入向量库；检索链路不感知。
    if settings.doc2query_enabled:
        if not settings.doc2query_model:
            raise ValueError(
                "DOC2QUERY_ENABLED=true 但 DOC2QUERY_MODEL 未配置；"
                "请指定用于生成伪问题的模型名。"
            )
        threshold = similarity_threshold_from_env()
        if threshold < 0.55:
            logger.warning(
                "doc2query 已启用但相似度阈值 %.2f 低于 0.55——"
                "评测显示 doc2query 会整体抬高 COSINE 分数，建议设为 0.60。",
                threshold,
            )
        expander = OllamaPseudoQueryGenerator(
            model=settings.doc2query_model,
            base_url=settings.doc2query_base_url or settings.ollama_base_url,
            timeout=settings.doc2query_timeout,
            per_chunk=settings.doc2query_per_chunk,
        )
        store = PseudoQueryExpandingStore(store, expander)
        logger.info(
            "doc2query 已启用：每块最多生成 %d 条伪问题（模型 %s）",
            settings.doc2query_per_chunk,
            settings.doc2query_model,
        )

    retrieval = RetrievalService(
        store,
        similarity_threshold=similarity_threshold_from_env(),
        max_results=DEFAULT_MAX_RESULTS,
    )
    ingestion = IngestionService(processor, store)
    metadata = MetadataStore()
    worker = IngestionWorker(metadata=metadata, ingestion=ingestion)
    return ServiceContainer(
        ingestion=ingestion,
        retrieval=retrieval,
        generation=GenerationService(
            retrieval,
            OpenAICompatibleGenerator(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                model=settings.llm_model,
            ),
            abstain_min_score=abstain_min_score_from_env(),
        ),
        collections=CollectionService(store),
        metadata=metadata,
        worker=worker,
    )
