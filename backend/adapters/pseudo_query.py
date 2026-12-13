"""doc2query 伪问题生成器：生产与评测共用。

从 eval/query_rewrite.py 抽出，消除评测侧与生产侧的重复实现。
生成调用走 OpenAI-compatible /api/chat，不绑定厂商；模块内不读环境变量，
配置由组合根注入。
"""

from __future__ import annotations

import json
import logging
import urllib.request
from typing import Sequence

from backend.domain.models import Chunk

logger = logging.getLogger(__name__)

# 伪问题元数据键：标记该块是伪问题，便于检索层按需过滤/展示。
PSEUDO_QUERY_FLAG = "pseudo_query"


def _chat(
    prompt: str,
    *,
    model: str,
    base_url: str,
    timeout: float,
    num_predict: int,
) -> str:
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
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        # 伪问题生成失败不阻断主入库：降级为空，调用方决定写原块还是跳过。
        logger.warning("doc2query 伪问题生成调用失败: %s", exc)
        return ""
    return body["message"]["content"].strip()


def _lines(text: str, limit: int) -> tuple[str, ...]:
    lines = [line.strip("- •").strip() for line in text.splitlines() if line.strip()]
    return tuple(lines[:limit])


class OllamaPseudoQueryGenerator:
    """逐要点 doc2query：为每块生成覆盖全部要点的口语化问题。"""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        timeout: float = 90.0,
        per_chunk: int = 4,
    ) -> None:
        if not model or not base_url:
            raise ValueError("doc2query 生成器必须配置 model 与 base_url")
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.per_chunk = per_chunk

    def generate(self, content: str) -> tuple[str, ...]:
        prompt = (
            "以下是知识库中的一个文档块，它通常包含多个独立要点：\n"
            f"{content}\n\n"
            "请针对这段内容里的**每一个要点**各写 1 条用户可能会提出的口语化问题，"
            "必须覆盖全部要点，不要只挑最显眼的一两个。要求：\n"
            "1. 用日常提问的措辞，不要照抄原文的术语，可以换一种说法。\n"
            "2. 一条问题对应一个要点；原文有几句就写几条。\n"
            "3. 每条一行，不要编号、不要解释、不要引号。\n\n输出："
        )
        text = _chat(
            prompt,
            model=self.model,
            base_url=self.base_url,
            timeout=self.timeout,
            num_predict=160,
        )
        return _lines(text, self.per_chunk)

    def expand(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        """展开为「原块 + 伪问题块」；伪问题块的 chunk_id 保持原值。"""
        expanded: list[Chunk] = []
        for chunk in chunks:
            expanded.append(chunk)
            metadata = dict(chunk.metadata)
            chunk_id = str(metadata.get("chunk_id", ""))
            for index, question in enumerate(
                self.generate(chunk.content)[: self.per_chunk]
            ):
                expanded.append(
                    Chunk(
                        content=question,
                        metadata={
                            **metadata,
                            # 唯一主键：同一原块的多条伪问题不能互相覆盖；
                            # chunk_id 保持原值，命中后自然映射回原块。
                            "row_id": f"{chunk_id}::pq{index}",
                            PSEUDO_QUERY_FLAG: True,
                        },
                    )
                )
        return expanded
