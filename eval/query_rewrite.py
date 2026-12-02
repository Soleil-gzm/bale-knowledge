"""查询改写实验：评测侧可插拔，未接入生产组合根。

提供两条互补策略，共用本地 ollama，不引入新依赖、不下载模型：

1. ``QueryRewriteStore``：在线把用户问题改写成 2 条检索表述，原问题与
   改写各检索一次，按 ``chunk_id`` 取最高 COSINE 分合并（score 语义不变，
   阈值口径与基线可直接比较）。
2. ``PseudoQueryStore``：离线为每个语料块生成「用户会怎么问」的伪问题
   （doc2query），作为额外文档写入索引，命中时映射回原 ``chunk_id``。
   在线零额外调用，适合解决「换个说法就漏召」的词汇鸿沟。

两者都以 ``--query-rewrite`` 开关控制，默认关闭；不传时评测行为完全不变。
"""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Any, Sequence

from backend.domain.models import Chunk, SearchHit

# 改写用的生成模型不预设品牌：启用实验时必须由 --rewrite-model 显式指定。
DEFAULT_MODEL = ""
DEFAULT_BASE_URL = "http://127.0.0.1:11434"


def _chat(prompt: str, *, model: str, base_url: str, timeout: float, num_predict: int) -> str:
    payload = json.dumps(
        {
            "model": model,
            "stream": False,
            "options": {"temperature": 0, "num_predict": num_predict},
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["message"]["content"].strip()


def _lines(text: str, limit: int) -> tuple[str, ...]:
    lines = [line.strip("- •").strip() for line in text.splitlines() if line.strip()]
    return tuple(lines[:limit])


def corpus_excerpt(chunks: Sequence[Chunk], *, per_chunk: int = 38) -> str:
    """从语料派生改写上下文：每行取一块的开头，不针对任何评测用例。"""
    return "\n".join(
        f"- {chunk.content.replace(chr(10), ' ')[:per_chunk]}" for chunk in chunks
    )


class OllamaQueryRewriter:
    """语料接地的在线查询改写器；按 query 缓存，多阈值扫描不重复调用。"""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 90.0,
        variants: int = 2,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.variants = variants
        self.excerpt = corpus_excerpt(chunks)
        self._cache: dict[str, tuple[str, ...]] = {}

    def rewrite(self, query: str) -> tuple[str, ...]:
        if query not in self._cache:
            prompt = (
                "以下是某技术知识库的文档片段节选，用于了解它实际使用的术语和书面表述：\n"
                f"{self.excerpt}\n\n"
                "把用户问题改写成 2 条更适合在该知识库中检索的表述。规则：\n"
                "1. 优先使用上面片段里出现过的术语、字段名、配置项名、接口名和书面表述。\n"
                "2. 保持原意，不要回答问题，不要编造片段里没有的具体数值。\n"
                "3. 每条一行，不要编号、不要解释、不要引号。\n\n"
                f"输入：{query}\n输出："
            )
            self._cache[query] = _lines(
                _chat(prompt, model=self.model, base_url=self.base_url, timeout=self.timeout, num_predict=96),
                self.variants,
            )
        return self._cache[query]


class OllamaPseudoQueryGenerator:
    """逐要点 doc2query：为每块生成覆盖全部要点的口语化问题。"""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 90.0,
        per_chunk: int = 4,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.per_chunk = per_chunk
        self._cache: dict[str, tuple[str, ...]] = {}

    def generate(self, content: str) -> tuple[str, ...]:
        if content not in self._cache:
            prompt = (
                "以下是知识库中的一个文档块，它通常包含多个独立要点：\n"
                f"{content}\n\n"
                "请针对这段内容里的**每一个要点**各写 1 条用户可能会提出的口语化问题，"
                "必须覆盖全部要点，不要只挑最显眼的一两个。要求：\n"
                "1. 用日常提问的措辞，不要照抄原文的术语，可以换一种说法。\n"
                "2. 一条问题对应一个要点；原文有几句就写几条。\n"
                "3. 每条一行，不要编号、不要解释、不要引号。\n\n输出："
            )
            self._cache[content] = _lines(
                _chat(prompt, model=self.model, base_url=self.base_url, timeout=self.timeout, num_predict=160),
                self.per_chunk,
            )
        return self._cache[content]


def _merge_max_score(rankings: Sequence[Sequence[SearchHit]], top_k: int) -> list[SearchHit]:
    """多路召回按 chunk_id 合并，保留最高分的那条 hit（score 仍是 COSINE）。"""
    best: dict[str, SearchHit] = {}
    for hits in rankings:
        for hit in hits:
            key = str(hit.chunk_id) if hit.chunk_id is not None else hit.content
            current = best.get(key)
            if current is None or hit.score > current.score:
                best[key] = hit
    return sorted(best.values(), key=lambda hit: hit.score, reverse=True)[:top_k]


class QueryRewriteStore:
    """原 query + 改写 query 多路召回，max-score 融合。"""

    def __init__(self, base: Any, rewriter: Any, *, variants: int = 2) -> None:
        self.base = base
        self.rewriter = rewriter
        self.variants = variants
        self.name = f"{getattr(base, 'name', 'unknown')}+query-rewrite"

    def add(self, chunks: list[Chunk], *, namespace: str) -> None:
        self.base.add(chunks, namespace=namespace)

    def search(
        self,
        query: str,
        *,
        namespace: str,
        top_k: int,
        filter_expression: str | None = None,
    ) -> list[SearchHit]:
        queries = (query, *self.rewriter.rewrite(query)[: self.variants])
        rankings = [
            self.base.search(
                text,
                namespace=namespace,
                top_k=max(top_k * 2, 10),
                filter_expression=filter_expression,
            )
            for text in queries
        ]
        return _merge_max_score(rankings, top_k)

    def info(self, namespace: str) -> dict[str, Any]:
        return self.base.info(namespace)

    def clear(self, namespace: str) -> bool:
        return self.base.clear(namespace)


class PseudoQueryStore:
    """doc2query 索引侧扩展：伪问题作为额外文档，命中映射回原 chunk_id。"""

    def __init__(self, base: Any, generator: Any, *, per_chunk: int = 4) -> None:
        self.base = base
        self.generator = generator
        self.per_chunk = per_chunk
        self.name = f"{getattr(base, 'name', 'unknown')}+doc2query"

    def add(self, chunks: list[Chunk], *, namespace: str) -> None:
        expanded: list[Chunk] = []
        for chunk in chunks:
            expanded.append(chunk)
            metadata = dict(chunk.metadata)
            chunk_id = str(metadata.get("chunk_id", ""))
            for index, question in enumerate(
                self.generator.generate(chunk.content)[: self.per_chunk]
            ):
                expanded.append(
                    Chunk(
                        content=question,
                        metadata={
                            **metadata,
                            # 唯一主键：同一原块的多条伪问题不能互相覆盖；
                            # chunk_id 保持原值，命中后自然映射回原块。
                            "row_id": f"{chunk_id}::pq{index}",
                            "pseudo_query": True,
                        },
                    )
                )
        self.base.add(expanded, namespace=namespace)

    def search(
        self,
        query: str,
        *,
        namespace: str,
        top_k: int,
        filter_expression: str | None = None,
    ) -> list[SearchHit]:
        hits = self.base.search(
            query,
            namespace=namespace,
            top_k=max(top_k * 4, 20),
            filter_expression=filter_expression,
        )
        return _merge_max_score([hits], top_k)

    def info(self, namespace: str) -> dict[str, Any]:
        return self.base.info(namespace)

    def clear(self, namespace: str) -> bool:
        return self.base.clear(namespace)
