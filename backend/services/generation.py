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

    # 轻量启发式：只按问题措辞打标签供调用方参考，不改变检索行为。
    # 规则取自通用问句措辞，不引用评测集内容，避免评测泄漏。
    _IDENTIFIER_HINTS = ("错误码", "编号", "id", "err_", "版本号")
    _COMPARISON_HINTS = ("区别", "对比", "相比", "差异", "不同", " vs ", "versus")
    _PROCEDURE_HINTS = ("如何", "怎么", "步骤", "流程", "配置")
    _DEFINITION_HINTS = ("是什么", "定义", "含义", "表示什么")

    @classmethod
    def classify_question(cls, question: str) -> str:
        """按问句措辞返回问题类型；不参与检索决策，仅作标签。"""
        text = (question or "").strip().lower()
        if not text:
            return "通用查询"
        if any(hint in text for hint in cls._IDENTIFIER_HINTS):
            return "精确编号查询"
        if any(hint in text for hint in cls._COMPARISON_HINTS):
            return "对比查询"
        if any(hint in text for hint in cls._PROCEDURE_HINTS):
            return "操作流程查询"
        if any(hint in text for hint in cls._DEFINITION_HINTS):
            return "事实定义查询"
        return "通用查询"
