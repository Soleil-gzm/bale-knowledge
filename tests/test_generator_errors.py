"""生成链路的失败语义：领域异常契约与适配器不泄漏细节。"""

import pytest

from backend.adapters.openai_generator import OpenAICompatibleGenerator
from backend.domain.errors import GenerationError, KnowledgeError, RetrievalError


@pytest.mark.parametrize(
    "error, code",
    [
        (KnowledgeError(), "internal_error"),
        (RetrievalError(), "retrieval_failed"),
        (GenerationError(), "generation_failed"),
    ],
)
def test_domain_errors_expose_safe_code_and_message(error, code):
    assert isinstance(error, KnowledgeError)
    assert error.code == code
    assert str(error) == error.public_message
    assert error.cause is None


def test_domain_error_keeps_cause_only_for_logging():
    cause = RuntimeError("secret-upstream-detail")
    error = GenerationError(cause=cause)

    assert error.cause is cause
    assert "secret-upstream-detail" not in str(error)


def test_openai_generator_raises_domain_error_without_leaking_details(monkeypatch):
    class FailingOpenAI:
        def __init__(self, **kwargs):
            raise RuntimeError("upstream error with secret-key=abc123")

    monkeypatch.setattr("openai.OpenAI", FailingOpenAI)
    generator = OpenAICompatibleGenerator(
        api_key="secret", base_url="http://llm.local/v1", model="test-model"
    )

    with pytest.raises(GenerationError) as exc_info:
        generator.generate("question", "evidence")

    assert exc_info.value.code == "generation_failed"
    assert "secret-key" not in str(exc_info.value)
    assert isinstance(exc_info.value.cause, RuntimeError)
