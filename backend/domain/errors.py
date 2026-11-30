"""服务链路失败的领域异常。

对外只暴露类别码 ``code`` 与安全的 ``public_message``；原始异常保存在
``cause`` 中，仅供服务端日志使用，避免把上游 SDK 的 Key / URL / 堆栈
泄漏给调用方。
"""

from __future__ import annotations


class KnowledgeError(Exception):
    """生成问答链路预期失败的基类。

    ``str(exc)`` 恒为对外安全文案，Adapter 可直接回显；排查用的真实异常见
    ``cause``。
    """

    code = "internal_error"
    public_message = "服务处理失败，请稍后重试。"

    def __init__(self, *, cause: BaseException | None = None):
        self.cause = cause
        super().__init__(self.public_message)


class RetrievalError(KnowledgeError):
    """检索阶段失败：向量库或 embedding 不可用。"""

    code = "retrieval_failed"
    public_message = "检索服务暂时不可用，请稍后重试。"


class GenerationError(KnowledgeError):
    """生成阶段失败：LLM 上游不可用或返回异常。"""

    code = "generation_failed"
    public_message = "生成服务暂时不可用，请稍后重试。"
