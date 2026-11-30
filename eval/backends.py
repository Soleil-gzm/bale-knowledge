"""评测可插拔检索后端。

都实现 backend.domain.ports.VectorStore，评测执行器无需关心差异：
- LexicalVectorStore：离线、确定性 TF-IDF 余弦检索，默认 baseline，不依赖 Milvus；
- OllamaMilvusStore：真实 Milvus 引擎（milvus-lite 本地库）+ 本地 ollama embedding；
- create_milvus_store：接入网络版 Milvus，需自行启动服务并配置 Embedding Provider。
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.domain.models import Chunk, SearchHit
from backend.stores.vector import MilvusVectorStore
from backend.vector_db_manager import VectorDatabaseManager

_WORD = re.compile(r"[a-z0-9_]+")
_HAN_RUN = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """中英混排分词：英文/数字按词，中文按字符二元组，无外部依赖。"""
    tokens = [match.group() for match in _WORD.finditer(text.lower())]
    for run in _HAN_RUN.findall(text):
        if len(run) > 1:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        else:
            tokens.append(run)
    return tokens


@dataclass
class _Index:
    docs: dict[str, Chunk] = field(default_factory=dict)
    counts: dict[str, Counter] = field(default_factory=dict)
    vectors: dict[str, dict[str, float]] = field(default_factory=dict)
    norms: dict[str, float] = field(default_factory=dict)
    df: Counter = field(default_factory=Counter)


class LexicalVectorStore:
    """确定性词法检索 baseline；分数为归一化余弦相似度，范围 [0, 1]。

    注意：这是词法匹配，不具备语义泛化能力。它的指标只作为回归基线，
    不能代表真实向量召回质量；接入 Milvus 后应重新跑同一份数据集对比。
    """

    name = "lexical-tfidf"

    def __init__(self) -> None:
        self._indexes: dict[str, _Index] = {}

    def add(self, chunks: list[Chunk], *, namespace: str) -> None:
        index = self._indexes.setdefault(namespace, _Index())
        for chunk in chunks:
            chunk_id = chunk.metadata.get("chunk_id")
            if not chunk_id:
                raise ValueError("评测语料的 chunk 必须带 chunk_id")
            chunk_id = str(chunk_id)
            if chunk_id in index.docs:
                continue
            counts = Counter(tokenize(chunk.content))
            index.docs[chunk_id] = chunk
            index.counts[chunk_id] = counts
            index.df.update(counts.keys())

        total = len(index.docs)
        for chunk_id, counts in index.counts.items():
            vector = {
                term: freq * (math.log((1 + total) / (1 + index.df[term])) + 1)
                for term, freq in counts.items()
            }
            index.vectors[chunk_id] = vector
            index.norms[chunk_id] = math.sqrt(sum(value * value for value in vector.values())) or 1.0

    def search(
        self,
        query: str,
        *,
        namespace: str,
        top_k: int,
        filter_expression: str | None = None,
    ) -> list[SearchHit]:
        index = self._indexes.get(namespace)
        if not index or not index.docs:
            return []

        total = len(index.docs)
        query_counts = Counter(tokenize(query))
        query_vector = {
            term: freq * (math.log((1 + total) / (1 + index.df.get(term, 0))) + 1)
            for term, freq in query_counts.items()
        }
        query_norm = math.sqrt(sum(value * value for value in query_vector.values())) or 1.0

        hits: list[SearchHit] = []
        for chunk_id, vector in index.vectors.items():
            dot = sum(weight * vector.get(term, 0.0) for term, weight in query_vector.items())
            if dot == 0:
                continue
            if filter_expression and not _match_expression(index.docs[chunk_id], filter_expression):
                continue
            hits.append(
                SearchHit(
                    content=index.docs[chunk_id].content,
                    score=dot / (query_norm * index.norms[chunk_id]),
                    namespace=namespace,
                    metadata=dict(index.docs[chunk_id].metadata),
                    source=str(index.docs[chunk_id].metadata.get("source")),
                    chunk_id=chunk_id,
                    document_id=str(index.docs[chunk_id].metadata.get("document_id")),
                )
            )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_k]

    def info(self, namespace: str) -> dict[str, Any]:
        return {"namespace": namespace, "chunks": len(self._indexes.get(namespace, _Index()).docs)}

    def clear(self, namespace: str) -> bool:
        self._indexes.pop(namespace, None)
        return True


_LITERAL = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*==\s*(\"[^\"]*\"|true|false|-?\d+(?:\.\d+)?)$")


def _match_expression(chunk: Chunk, expression: str) -> bool:
    """求值 filters_to_expression 生成的等值 conjunction；仅用于评测替身。"""
    for clause in expression.split(" and "):
        match = _LITERAL.fullmatch(clause.strip())
        if not match:
            raise ValueError(f"评测后端不支持的过滤表达式: {clause!r}")
        key, literal = match.groups()
        if literal.startswith('"'):
            expected: Any = literal[1:-1]
        elif literal in ("true", "false"):
            expected = literal == "true"
        elif "." in literal:
            expected = float(literal)
        else:
            expected = int(literal)
        if chunk.metadata.get(key) != expected:
            return False
    return True


def create_milvus_store(
    milvus_host: str | None = None,
    milvus_port: str | None = None,
    embedding_model: str | None = None,
    dashscope_api_key: str | None = None,
) -> MilvusVectorStore:
    """构造真实 Milvus 后端；调用方需保证服务与 Embedding Provider 可用。"""
    manager = VectorDatabaseManager(
        milvus_host=milvus_host,
        milvus_port=milvus_port,
        embedding_model=embedding_model,
        dashscope_api_key=dashscope_api_key,
    )
    return MilvusVectorStore(manager)


class OllamaEmbeddings:
    """调用本地 ollama /api/embed；无外部网络、无 torch 依赖。"""

    def __init__(
        self,
        model: str = "qwen3-embedding:0.6b",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.url = f"{base_url.rstrip('/')}/api/embed"
        self.timeout = timeout

    def embed(self, texts: list[str]) -> list[list[float]]:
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


class OllamaMilvusStore:
    """milvus-lite 本地库 + 本地 ollama embedding 的真实向量检索后端。

    每个 namespace 对应一个 collection，字段与主链路一致（content/vector +
    chunk_id/document_id/source 元数据）。COSINE 距离越大越相似。
    """

    name = "ollama-milvus-lite"

    def __init__(
        self,
        db_path: str = "eval/.milvus-db/eval.db",
        *,
        model: str = "qwen3-embedding:0.6b",
        base_url: str = "http://127.0.0.1:11434",
        dimension: int | None = None,
    ) -> None:
        from pymilvus import DataType, MilvusClient

        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.client = MilvusClient(db_path)
        self.embeddings = OllamaEmbeddings(model=model, base_url=base_url)
        self.dimension = dimension
        self.DataType = DataType

    def _collection(self, namespace: str) -> str:
        return namespace

    def _ensure_collection(self, namespace: str) -> None:
        name = self._collection(namespace)
        if self.client.has_collection(name):
            return
        if self.dimension is None:
            self.dimension = len(self.embeddings.embed(["dimension probe"])[0])
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(
            field_name="id", datatype=self.DataType.VARCHAR, max_length=128, is_primary=True
        )
        schema.add_field(
            field_name="vector", datatype=self.DataType.FLOAT_VECTOR, dim=self.dimension
        )
        schema.add_field(field_name="content", datatype=self.DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="chunk_id", datatype=self.DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="document_id", datatype=self.DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="source", datatype=self.DataType.VARCHAR, max_length=256)
        index = self.client.prepare_index_params()
        index.add_index(
            field_name="vector", index_type="FLAT", metric_type="COSINE", params={}
        )
        self.client.create_collection(
            collection_name=name, schema=schema, index_params=index
        )

    def add(self, chunks: list[Chunk], *, namespace: str) -> None:
        if not chunks:
            return
        self._ensure_collection(namespace)
        vectors = self.embeddings.embed([chunk.content for chunk in chunks])
        rows = []
        for chunk, vector in zip(chunks, vectors):
            rows.append(
                {
                    "id": str(chunk.metadata["chunk_id"]),
                    "vector": vector,
                    "content": chunk.content,
                    "chunk_id": str(chunk.metadata["chunk_id"]),
                    "document_id": str(chunk.metadata.get("document_id", "")),
                    "source": str(chunk.metadata.get("source", "")),
                }
            )
        self.client.insert(collection_name=self._collection(namespace), data=rows)

    def search(
        self,
        query: str,
        *,
        namespace: str,
        top_k: int,
        filter_expression: str | None = None,
    ) -> list[SearchHit]:
        name = self._collection(namespace)
        if not self.client.has_collection(name):
            return []
        query_vector = self.embeddings.embed([query])[0]
        raw = self.client.search(
            collection_name=name,
            data=[query_vector],
            limit=top_k,
            output_fields=["content", "chunk_id", "document_id", "source"],
            filter=filter_expression,
        )
        hits: list[SearchHit] = []
        for item in raw[0]:
            entity = item["entity"]
            hits.append(
                SearchHit(
                    content=entity["content"],
                    score=float(item["distance"]),
                    namespace=namespace,
                    metadata={
                        "chunk_id": entity["chunk_id"],
                        "document_id": entity["document_id"],
                        "source": entity["source"],
                    },
                    source=entity["source"],
                    chunk_id=entity["chunk_id"],
                    document_id=entity["document_id"],
                )
            )
        return hits

    def info(self, namespace: str) -> dict[str, Any]:
        name = self._collection(namespace)
        if not self.client.has_collection(name):
            return {"namespace": namespace, "chunks": 0}
        return {"namespace": namespace, "chunks": self.client.get_collection_stats(name)["row_count"]}

    def clear(self, namespace: str) -> bool:
        name = self._collection(namespace)
        if self.client.has_collection(name):
            self.client.drop_collection(name)
        return True
