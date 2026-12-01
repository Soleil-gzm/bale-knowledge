"""旧向量检索入口的兼容门面；新代码应直接使用应用服务。

门面只负责 Document / AnswerResult 的结构转换，服务实例一律来自
composition.create_services()，避免在此处出现第二个组合根导致检索口径漂移。
"""

from dataclasses import dataclass
from typing import List, Tuple

from langchain_core.documents import Document

from .composition import ServiceContainer, create_services
from .domain.constants import DEFAULT_TOP_K
from .domain.models import SearchHit
from .services.generation import GenerationService


@dataclass
class AnswerResult:
    """旧问答入口的返回结构。"""

    answer: str
    question_type: str
    source_documents: List[Document]
    scores: List[float]


class VectorRetriever:
    """将旧 Document API 委托给已组装好的应用服务。

    构造参数由 db_manager 改为 ServiceContainer：装配只在 composition 发生
    一次，阈值、max_results 与拒答底线全部沿用它读到的环境变量与常量。
    门面不再暴露 similarity_threshold / max_results，避免形成第二套口径。
    """

    def __init__(self, services: ServiceContainer | None = None):
        self.services = services if services is not None else create_services()
        self.retrieval_service = self.services.retrieval
        self.generation_service = self.services.generation

    def search_similar_content(
        self,
        query: str,
        collection_name: str,
        k: int = DEFAULT_TOP_K,
        filter_expression: str = None,
        include_scores: bool = True,
    ) -> List[Tuple[Document, float]]:
        """保留旧 (Document, score) 返回结构；候选数统一走应用服务默认值。"""
        hits = self.retrieval_service.search_sync(
            query,
            namespace=collection_name,
            top_k=k,
            filter_expression=filter_expression,
        )
        return [(self._to_document(hit), hit.score) for hit in hits]

    def answer_question(
        self,
        question: str,
        collection_name: str,
        k: int = DEFAULT_TOP_K,
        filter_expression: str = None,
    ) -> AnswerResult:
        """保留旧 AnswerResult，同时由 GenerationService 编排。"""
        result = self.generation_service.answer(
            question,
            namespace=collection_name,
            top_k=k,
            filter_expression=filter_expression,
        )
        return AnswerResult(
            answer=result.answer,
            question_type=result.question_type,
            source_documents=[self._to_document(hit) for hit in result.sources],
            scores=[hit.score for hit in result.sources],
        )

    @staticmethod
    def _to_document(hit: SearchHit) -> Document:
        return Document(page_content=hit.content, metadata=dict(hit.metadata))


class QuestionClassifier:
    @classmethod
    def classify_question(cls, question: str) -> str:
        return GenerationService.classify_question(question)


def main():
    """手动测试旧问答入口；装配与正式入口完全一致。"""
    try:
        services = create_services()
        retriever = VectorRetriever(services)
        print("向量系统初始化成功")
    except Exception as exc:
        print(f"向量系统初始化失败: {exc}")
        return

    collection_name = "agent_rag"
    info = services.collections.info(collection_name)
    if not info.get("is_initialized"):
        print(f"集合 '{collection_name}' 不存在，正在创建并添加数据...")
        print("请先手动上传数据以进行测试。")

    test_questions = [
        "Milvus 是什么？",
        "如何将文本上传到向量数据库？",
        "RAG 工作流程的关键步骤是什么？",
    ]

    print("\n--- 测试问答功能 ---")
    for question in test_questions:
        print(f"\n问题: {question}")
        result = retriever.answer_question(question, collection_name=collection_name)
        print(f"回答: {result.answer}")
        print(f"检索分数: {result.scores}")
        print(f"问题类型: {result.question_type}")
        print(f"参考来源数: {len(result.source_documents)}")


if __name__ == "__main__":
    main()
