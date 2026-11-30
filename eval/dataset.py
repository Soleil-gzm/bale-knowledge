"""Golden set 数据模型与加载。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from backend.domain.models import Chunk


@dataclass(frozen=True, slots=True)
class GoldenCase:
    """一条标注问题：查询 + 期望命中的 chunk_id 集合 + 问题类别。"""

    id: str
    query: str
    relevant_chunk_ids: frozenset[str]
    category: str

    @property
    def is_unanswerable(self) -> bool:
        """知识库内无答案的问题，用于评测拒答行为。"""
        return not self.relevant_chunk_ids


@dataclass(frozen=True, slots=True)
class GoldenSet:
    namespace: str
    chunks: tuple[Chunk, ...]
    cases: tuple[GoldenCase, ...]


def load_golden_set(path: str | Path) -> GoldenSet:
    """从 JSON 文件加载评测集，校验 chunk_id 引用完整性。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    namespace = payload["namespace"]

    chunks = []
    seen = set()
    for item in payload["corpus"]:
        chunk_id = item["chunk_id"]
        if chunk_id in seen:
            raise ValueError(f"语料中 chunk_id 重复: {chunk_id}")
        seen.add(chunk_id)
        chunks.append(
            Chunk(
                content=item["content"],
                metadata={
                    "chunk_id": chunk_id,
                    "document_id": item.get("document_id", chunk_id),
                    "source": item.get("source", chunk_id),
                },
            )
        )

    cases = []
    case_ids = set()
    for item in payload["cases"]:
        if item["id"] in case_ids:
            raise ValueError(f"用例 id 重复: {item['id']}")
        case_ids.add(item["id"])
        relevant = frozenset(item.get("relevant_chunk_ids", ()))
        unknown = relevant - seen
        if unknown:
            raise ValueError(f"用例 {item['id']} 引用了不存在的 chunk_id: {sorted(unknown)}")
        cases.append(
            GoldenCase(
                id=item["id"],
                query=item["query"],
                relevant_chunk_ids=relevant,
                category=item["category"],
            )
        )

    return GoldenSet(namespace=namespace, chunks=tuple(chunks), cases=tuple(cases))
