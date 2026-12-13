"""集中读取进程环境，产出不可变的运行时配置。

拆分前这些 os.getenv 散落在 VectorDatabaseManager.__init__ 里；现在只有
composition（生产组合根）与 eval 装配调用 from_env()，其余组件只读传入的
settings，不再各自读环境变量。

模型选择一律由配置驱动：模块内不预设任何厂商名或具体模型名。生成端的
LLM_* 三项默认留空，由使用方按实际接入的推理服务填写；Embedding 侧保留
本地推理服务的默认模型，仅为让项目开箱可跑，可通过 OLLAMA_EMBEDDING_MODEL
换成任意已拉取的模型。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# 与原先 manager 模块级行为一致：按包内路径加载 backend/.env。
# 这是环境变量加载（幂等），不是日志配置；root logger 仍只由进程入口设置。
load_dotenv(dotenv_path=Path(__file__).parent / ".env")


@dataclass(frozen=True, slots=True)
class MilvusSettings:
    """生产链路与评测装配共用的一份配置快照。"""

    milvus_host: str = "127.0.0.1"
    milvus_port: str = "19530"
    milvus_uri: str = ""
    collection_name: str = "agent_rag"
    embedding_provider: str = "ollama"
    ollama_model: str = "qwen3-embedding:0.6b"
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_model: str = ""
    chunk_size: int = 500
    chunk_overlap: int = 50

    # doc2query 索引扩展：默认关闭，显式启用。
    # 启用后入库时为每个块生成伪问题写入向量库；检索链路不变。
    # 注意：评测显示启用后 COSINE 分数整体抬高，需同步重扫阈值（建议 0.60）。
    doc2query_enabled: bool = False
    doc2query_model: str = ""
    doc2query_base_url: str = ""
    doc2query_api_key: str = ""
    doc2query_per_chunk: int = 4
    doc2query_timeout: float = 90.0

    @classmethod
    def from_env(cls, **overrides: object) -> "MilvusSettings":
        """显式参数 > 环境变量 > 默认值。

        注意 MILVUS_DB_PATH：MILVUS_URI 是 pymilvus 自己的变量，它在 import
        阶段按 HTTP URL 解析，传本地文件路径会直接抛异常，因此不能复用。
        chunk_size / chunk_overlap 沿用原行为，只接受显式参数，不读环境变量。
        """

        def raw(key: str, env_name: str, default: object) -> object:
            explicit = overrides.get(key)
            if explicit is not None:
                return explicit
            value = os.getenv(env_name)
            return default if value is None else value

        chunk_size = overrides.get("chunk_size")
        chunk_overlap = overrides.get("chunk_overlap")

        def _bool(key: str, env_name: str, default: object) -> bool:
            value = raw(key, env_name, default)
            if isinstance(value, bool):
                return value
            return str(value).strip().lower() in {"1", "true", "yes", "on"}

        return cls(
            milvus_host=str(raw("milvus_host", "MILVUS_HOST", "127.0.0.1")),
            milvus_port=str(raw("milvus_port", "MILVUS_PORT", "19530")),
            milvus_uri=str(raw("milvus_uri", "MILVUS_DB_PATH", "")).strip(),
            collection_name=str(raw("collection_name", "COLLECTION_NAME", "agent_rag")),
            embedding_provider=str(
                raw("embedding_provider", "EMBEDDING_PROVIDER", "ollama")
            ).lower(),
            ollama_model=str(
                raw("ollama_model", "OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:0.6b")
            ),
            ollama_base_url=str(
                raw("ollama_base_url", "OLLAMA_BASE_URL", "http://127.0.0.1:11434")
            ),
            llm_api_key=str(raw("llm_api_key", "LLM_API_KEY", "")),
            llm_base_url=str(raw("llm_base_url", "LLM_BASE_URL", "")).strip(),
            llm_model=str(raw("llm_model", "LLM_MODEL", "")).strip(),
            chunk_size=500 if chunk_size is None else int(chunk_size),
            chunk_overlap=50 if chunk_overlap is None else int(chunk_overlap),
            doc2query_enabled=_bool("doc2query_enabled", "DOC2QUERY_ENABLED", False),
            doc2query_model=str(raw("doc2query_model", "DOC2QUERY_MODEL", "")),
            doc2query_base_url=str(
                raw("doc2query_base_url", "DOC2QUERY_BASE_URL", "")
            ).strip(),
            doc2query_api_key=str(raw("doc2query_api_key", "DOC2QUERY_API_KEY", "")),
            doc2query_per_chunk=int(
                raw("doc2query_per_chunk", "DOC2QUERY_PER_CHUNK", 4)
            ),
            doc2query_timeout=float(
                raw("doc2query_timeout", "DOC2QUERY_TIMEOUT", 90.0)
            ),
        )
