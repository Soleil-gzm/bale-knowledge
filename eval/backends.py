"""评测可插拔检索后端。

都实现 backend.domain.ports.VectorStore，评测执行器无需关心差异：
- LexicalVectorStore：离线、确定性 TF-IDF 余弦检索，历史 baseline，保留用于 A/B；
- MilvusBM25Store：Milvus 原生 BM25 稀疏检索（评测实验，score 为引擎原始负分）；
- OllamaMilvusStore：真实 Milvus 引擎（milvus-lite 本地库）+ 本地 ollama embedding；
- MilvusHybridStore：dense + sparse 同集合，引擎内 RRFRanker 融合（评测实验）；
- create_milvus_store：接入网络版 Milvus，需自行启动服务并配置 Embedding Provider。

词法侧的 analyzer / 索引 / 融合常量集中在
``backend.adapters.lexical_schema``；当前仅评测侧引用，未来生产上移
BM25 / 混合检索时复用同一份配置，避免评测与线上各自实现一套分词。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from backend.adapters.lexical_schema import (
    BM25_ANALYZER_PARAMS,
    BM25_INDEX_TYPE,
    BM25_METRIC_TYPE,
    DENSE_METRIC_TYPE,
    RRF_K,
)
from backend.adapters.milvus import MilvusGateway
from backend.adapters.ollama_embeddings import OllamaEmbeddings
from backend.config import MilvusSettings
from backend.domain.models import Chunk, SearchHit
from backend.stores.vector import MilvusVectorStore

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


class MilvusBM25Store:
    """Milvus 原生 BM25 稀疏检索后端。

    与自实现 TF-IDF 不同：分词由 Milvus 的 jieba analyzer 完成，倒排索引由
    Milvus 维护，score 是引擎原始 distance（负值，越接近 0 越相关），不能用
    TF-IDF 或 COSINE 的阈值口径解释。命中仍按 ``chunk_id`` 映射回原语料块，
    doc2query 伪问题用 ``row_id`` 作唯一主键。
    """

    name = "milvus-bm25"

    def __init__(self, db_path: str = "eval/.milvus-db/bm25.db") -> None:
        from pymilvus import DataType, Function, FunctionType, MilvusClient

        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.client = MilvusClient(db_path)
        self.DataType = DataType
        self.Function = Function
        self.FunctionType = FunctionType

    def _ensure_collection(self, namespace: str) -> None:
        if self.client.has_collection(namespace):
            return
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(
            field_name="id", datatype=self.DataType.VARCHAR, max_length=128, is_primary=True
        )
        schema.add_field(
            field_name="content",
            datatype=self.DataType.VARCHAR,
            max_length=65535,
            enable_analyzer=True,
            analyzer_params=dict(BM25_ANALYZER_PARAMS),
        )
        schema.add_field(field_name="sparse", datatype=self.DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field(field_name="chunk_id", datatype=self.DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="document_id", datatype=self.DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="source", datatype=self.DataType.VARCHAR, max_length=256)
        schema.add_function(
            self.Function(
                name="bm25",
                function_type=self.FunctionType.BM25,
                input_field_names=["content"],
                output_field_names=["sparse"],
            )
        )
        index = self.client.prepare_index_params()
        index.add_index(
            field_name="sparse",
            index_type=BM25_INDEX_TYPE,
            metric_type=BM25_METRIC_TYPE,
            params={},
        )
        self.client.create_collection(collection_name=namespace, schema=schema, index_params=index)

    def add(self, chunks: list[Chunk], *, namespace: str) -> None:
        if not chunks:
            return
        self._ensure_collection(namespace)
        rows = [
            {
                "id": str(chunk.metadata.get("row_id", chunk.metadata["chunk_id"])),
                "content": chunk.content,
                "chunk_id": str(chunk.metadata["chunk_id"]),
                "document_id": str(chunk.metadata.get("document_id", "")),
                "source": str(chunk.metadata.get("source", "")),
            }
            for chunk in chunks
        ]
        self.client.insert(collection_name=namespace, data=rows)

    def search(
        self,
        query: str,
        *,
        namespace: str,
        top_k: int,
        filter_expression: str | None = None,
    ) -> list[SearchHit]:
        if not self.client.has_collection(namespace):
            return []
        raw = self.client.search(
            collection_name=namespace,
            data=[query],
            anns_field="sparse",
            search_params={"metric_type": BM25_METRIC_TYPE, "params": {}},
            limit=top_k,
            output_fields=["content", "chunk_id", "document_id", "source"],
            filter=filter_expression or None,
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
        if not self.client.has_collection(namespace):
            return {"namespace": namespace, "chunks": 0}
        return {"namespace": namespace, "chunks": self.client.get_collection_stats(namespace)["row_count"]}

    def clear(self, namespace: str) -> bool:
        if self.client.has_collection(namespace):
            self.client.drop_collection(namespace)
        return True


def create_milvus_store(
    milvus_host: str | None = None,
    milvus_port: str | None = None,
) -> MilvusVectorStore:
    """构造评测用网络版 Milvus 后端；调用方需保证服务与 Embedding Provider 可用。

    这是评测侧的独立工厂，复用生产的 ``MilvusGateway`` / ``MilvusVectorStore``
    做真实向量检索对照，并非生产组合根（``backend.composition.create_services``）。
    """
    settings = MilvusSettings.from_env(
        milvus_host=milvus_host,
        milvus_port=milvus_port,
    )
    return MilvusVectorStore(MilvusGateway(settings))


def _embed(embeddings: OllamaEmbeddings, texts: list[str]) -> list[list[float]]:
    """复用生产 OllamaEmbeddings 的批量接口。"""
    return embeddings.embed_documents(texts)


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
            self.dimension = len(_embed(self.embeddings, ["dimension probe"])[0])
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
        vectors = _embed(self.embeddings, [chunk.content for chunk in chunks])
        rows = []
        for chunk, vector in zip(chunks, vectors):
            rows.append(
                {
                    # row_id 允许同一 chunk_id 挂多行（doc2query 伪问题）；
                    # chunk_id 字段仍保留原值，检索命中才能映射回原始语料块。
                    "id": str(chunk.metadata.get("row_id", chunk.metadata["chunk_id"])),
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
        query_vector = _embed(self.embeddings, [query])[0]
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


class MilvusHybridStore:
    """同一 Milvus 集合内 dense + sparse 两路召回，引擎内 RRFRanker 融合。

    仅用于评测实验，未接生产组合根。``score`` 是引擎返回的原始 RRF 分
    （约 ``1/(k+rank)``，本地实测 0.01~0.03），不是相似度，阈值必须重扫。
    过滤由 Milvus 在两路请求里分别执行，不再需要评测侧的表达式求值替身。
    """

    name = "milvus-hybrid-rrf"

    def __init__(
        self,
        db_path: str = "eval/.milvus-db/hybrid.db",
        *,
        model: str = "qwen3-embedding:0.6b",
        base_url: str = "http://127.0.0.1:11434",
        dimension: int | None = None,
    ) -> None:
        from pymilvus import (
            AnnSearchRequest,
            DataType,
            Function,
            FunctionType,
            MilvusClient,
            RRFRanker,
        )

        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.client = MilvusClient(db_path)
        self.embeddings = OllamaEmbeddings(model=model, base_url=base_url)
        self.dimension = dimension
        self.DataType = DataType
        self.Function = Function
        self.FunctionType = FunctionType
        self.AnnSearchRequest = AnnSearchRequest
        self.RRFRanker = RRFRanker

    def _ensure_collection(self, namespace: str) -> None:
        if self.client.has_collection(namespace):
            return
        if self.dimension is None:
            self.dimension = len(_embed(self.embeddings, ["dimension probe"])[0])
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(
            field_name="id", datatype=self.DataType.VARCHAR, max_length=128, is_primary=True
        )
        schema.add_field(
            field_name="vector", datatype=self.DataType.FLOAT_VECTOR, dim=self.dimension
        )
        schema.add_field(
            field_name="content",
            datatype=self.DataType.VARCHAR,
            max_length=65535,
            enable_analyzer=True,
            analyzer_params=dict(BM25_ANALYZER_PARAMS),
        )
        schema.add_field(field_name="sparse", datatype=self.DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field(field_name="chunk_id", datatype=self.DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="document_id", datatype=self.DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="source", datatype=self.DataType.VARCHAR, max_length=256)
        schema.add_function(
            self.Function(
                name="bm25",
                function_type=self.FunctionType.BM25,
                input_field_names=["content"],
                output_field_names=["sparse"],
            )
        )
        index = self.client.prepare_index_params()
        index.add_index(
            field_name="vector", index_type="FLAT", metric_type=DENSE_METRIC_TYPE, params={}
        )
        index.add_index(
            field_name="sparse",
            index_type=BM25_INDEX_TYPE,
            metric_type=BM25_METRIC_TYPE,
            params={},
        )
        self.client.create_collection(collection_name=namespace, schema=schema, index_params=index)

    def add(self, chunks: list[Chunk], *, namespace: str) -> None:
        if not chunks:
            return
        self._ensure_collection(namespace)
        vectors = _embed(self.embeddings, [chunk.content for chunk in chunks])
        rows = [
            {
                "id": str(chunk.metadata.get("row_id", chunk.metadata["chunk_id"])),
                "vector": vector,
                "content": chunk.content,
                "chunk_id": str(chunk.metadata["chunk_id"]),
                "document_id": str(chunk.metadata.get("document_id", "")),
                "source": str(chunk.metadata.get("source", "")),
            }
            for chunk, vector in zip(chunks, vectors)
        ]
        self.client.insert(collection_name=namespace, data=rows)

    def search(
        self,
        query: str,
        *,
        namespace: str,
        top_k: int,
        filter_expression: str | None = None,
    ) -> list[SearchHit]:
        if not self.client.has_collection(namespace):
            return []
        query_vector = _embed(self.embeddings, [query])[0]
        requests = [
            self.AnnSearchRequest(
                data=[query_vector],
                anns_field="vector",
                param={"metric_type": DENSE_METRIC_TYPE, "params": {}},
                limit=top_k,
                filter=filter_expression or None,
            ),
            self.AnnSearchRequest(
                data=[query],
                anns_field="sparse",
                param={"metric_type": BM25_METRIC_TYPE, "params": {}},
                limit=top_k,
                filter=filter_expression or None,
            ),
        ]
        raw = self.client.hybrid_search(
            collection_name=namespace,
            reqs=requests,
            ranker=self.RRFRanker(RRF_K),
            limit=top_k,
            output_fields=["content", "chunk_id", "document_id", "source"],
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
        if not self.client.has_collection(namespace):
            return {"namespace": namespace, "chunks": 0}
        return {"namespace": namespace, "chunks": self.client.get_collection_stats(namespace)["row_count"]}

    def clear(self, namespace: str) -> bool:
        if self.client.has_collection(namespace):
            self.client.drop_collection(namespace)
        return True


class RerankVectorStore:
    """在任意召回后端之后加一层 cross-encoder 重排。

    两段式：先用底层后端召回 ``recall_k`` 条候选，再用 reranker 对
    (query, document) 成对打分，按新分数排序后取 ``top_k``。

    ``score`` 是 reranker 的「能回答」概率，语义与 COSINE 不同，阈值需重扫。
    原始召回分数保留在 ``metadata['retrieval_score']``，便于分析「重排把谁
    提上来、把谁压下去」。

    评分结果按 ``(query, chunk_id)`` 缓存：同一个 store 实例会在多个阈值下
    被反复查询，缓存避免对同一批候选重复前向。
    """

    def __init__(self, base: Any, reranker: Any, *, recall_k: int = 20) -> None:
        self.base = base
        self.reranker = reranker
        self.recall_k = recall_k
        self.name = f"{getattr(base, 'name', 'unknown')}+rerank"
        self._cache: dict[tuple[str, str], float] = {}

    def add(self, chunks: list[Chunk], *, namespace: str) -> None:
        self._cache.clear()
        self.base.add(chunks, namespace=namespace)

    def _scores(self, query: str, hits: list[SearchHit]) -> list[float]:
        keys = [str(hit.chunk_id) if hit.chunk_id is not None else hit.content for hit in hits]
        missing = [
            (index, hit)
            for index, (hit, key) in enumerate(zip(hits, keys))
            if (query, key) not in self._cache
        ]
        if missing:
            fresh = self.reranker.score(query, [hit.content for _, hit in missing])
            for (index, hit), value in zip(missing, fresh):
                self._cache[(query, keys[index])] = float(value)
        return [self._cache[(query, key)] for key in keys]

    def search(
        self,
        query: str,
        *,
        namespace: str,
        top_k: int,
        filter_expression: str | None = None,
    ) -> list[SearchHit]:
        candidates = self.base.search(
            query,
            namespace=namespace,
            top_k=max(top_k, self.recall_k),
            filter_expression=filter_expression,
        )
        if not candidates:
            return []
        scores = self._scores(query, candidates)
        reranked = [
            replace(hit, score=value, metadata={**hit.metadata, "retrieval_score": hit.score})
            for hit, value in zip(candidates, scores)
        ]
        reranked.sort(key=lambda hit: hit.score, reverse=True)
        return reranked[:top_k]

    def info(self, namespace: str) -> dict[str, Any]:
        return self.base.info(namespace)

    def clear(self, namespace: str) -> bool:
        self._cache.clear()
        return self.base.clear(namespace)
