"""模型选择由配置驱动：生产链路不预设厂商或模型品牌。"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.adapters.openai_generator import OpenAICompatibleGenerator
from backend.config import MilvusSettings
from backend.domain.errors import GenerationError

# 这些是曾经写死在代码里的厂商 / 模型名，清理后不应再出现在生产链路源码中。
FORBIDDEN_BRAND_TOKENS = (
    "dashscope",
    "aliyuncs",
    "qwen-plus",
    "qwen2.5",
    "text-embedding-v1",
)

NEUTRAL_SOURCES = (
    "backend/config.py",
    "backend/composition.py",
    "backend/api_integration.py",
    "backend/adapters/embeddings.py",
    "backend/adapters/openai_generator.py",
    "eval/query_rewrite.py",
)


@pytest.mark.parametrize("rel_path", NEUTRAL_SOURCES)
def test_no_vendor_or_model_brand_in_source(rel_path):
    root = Path(__file__).resolve().parents[1]
    text = (root / rel_path).read_text(encoding="utf-8").lower()
    for token in FORBIDDEN_BRAND_TOKENS:
        assert token not in text, f"{rel_path} 仍写死品牌词 {token}"


def test_llm_settings_are_empty_until_configured(monkeypatch):
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)

    settings = MilvusSettings.from_env()

    assert (settings.llm_api_key, settings.llm_base_url, settings.llm_model) == ("", "", "")


def test_llm_settings_accept_any_provider_configuration(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "any-key")
    monkeypatch.setenv("LLM_BASE_URL", "http://any-inference-host/v1")
    monkeypatch.setenv("LLM_MODEL", "any-model-name")

    settings = MilvusSettings.from_env()

    assert settings.llm_api_key == "any-key"
    assert settings.llm_base_url == "http://any-inference-host/v1"
    assert settings.llm_model == "any-model-name"


def test_generator_fails_fast_when_endpoint_or_model_missing():
    with pytest.raises(GenerationError) as exc_info:
        OpenAICompatibleGenerator().generate("question", "evidence")

    assert exc_info.value.code == "generation_failed"
    assert isinstance(exc_info.value.cause, ValueError)


def test_generator_uses_injected_config_not_environment(monkeypatch):
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured["client"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)

    generator = OpenAICompatibleGenerator(
        api_key="any-key", base_url="http://any-host/v1", model="any-model"
    )

    assert generator.generate("question", "evidence") == "answer"
    assert captured["client"] == {"api_key": "any-key", "base_url": "http://any-host/v1"}
    assert captured["model"] == "any-model"
