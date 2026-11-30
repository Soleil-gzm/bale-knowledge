"""检索与答案生成解耦的应用服务。"""

import logging
from typing import Any

from backend.domain.errors import GenerationError, KnowledgeError, RetrievalError
from backend.domain.models import Answer
from backend.domain.ports import AnswerGenerator
from backend.services.retrieval import RetrievalService

logger = logging.getLogger(__name__)


class GenerationService:
    def __init__(self, retriever: RetrievalService, generator: AnswerGenerator):
        self.retriever = retriever
        self.generator = generator

    def answer(
        self,
        question: str,
        *,
        namespace: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
        filter_expression: str | None = None,
    ) -> Answer:
        """成功返回带来源的 ``Answer``；失败抛 ``KnowledgeError`` 子类。

        失败不再伪装成答案：检索与生成阶段的异常统一归一化为带类别码的
        领域异常，由 Adapter 映射为 HTTP 错误响应。
        """
        question_type = self.classify_question(question)
        try:
            sources = self.retriever.search_sync(
                question,
                namespace=namespace,
                filters=filters,
                top_k=top_k,
                filter_expression=filter_expression,
            )
        except KnowledgeError:
            raise
        except Exception as exc:
            logger.error("检索失败: %s", exc)
            raise RetrievalError(cause=exc) from exc

        context = "\n\n".join(
            f"参考资料{index}: {hit.content}"
            for index, hit in enumerate(sources, start=1)
        )
        try:
            answer = self.generator.generate(question, context)
        except KnowledgeError:
            raise
        except Exception as exc:
            logger.error("生成失败: %s", exc)
            raise GenerationError(cause=exc) from exc

        return Answer(
            answer=answer,
            question_type=question_type,
            sources=sources,
        )

    @staticmethod
    def classify_question(question: str) -> str:
        return "通用查询"
