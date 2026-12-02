"""通用 Chat Completions 答案生成适配器。

端点、模型名与凭据全部由调用方注入：模块内不预设任何厂商名或模型名，
也不直接读取环境变量。换成任意兼容该接口格式的推理服务只需改配置，
不需要改这里的代码。
"""

import logging

from backend.domain.errors import GenerationError

logger = logging.getLogger(__name__)


class OpenAICompatibleGenerator:
    def __init__(self, *, api_key: str = "", base_url: str = "", model: str = ""):
        self._api_key = api_key
        self._base_url = base_url
        self._model = model

    def generate(self, question: str, context: str) -> str:
        if not self._base_url or not self._model:
            logger.error(
                "生成端点未配置：请设置 LLM_BASE_URL 与 LLM_MODEL"
                "（可为任意 OpenAI-compatible 推理服务），必要时补 LLM_API_KEY。"
            )
            raise GenerationError(cause=ValueError("LLM_BASE_URL / LLM_MODEL 未配置"))

        try:
            from openai import OpenAI

            # 客户端要求 key 非空；本地推理服务一般不校验，留空时给中性占位。
            client = OpenAI(
                api_key=self._api_key or "not-needed",
                base_url=self._base_url,
            )

            system_prompt = (
                "你是知识库问答助手。只能依据提供的【参考资料】回答用户的问题。\n"
                "如果参考资料为空、与问题无关或不足以回答，请明确回复"
                "'知识库中没有足够的相关资料，无法回答该问题'，不要使用通用知识编造或推测。\n"
                "回答要简洁、准确、有条理，并尽量标明依据的是第几条参考资料。"
            )
            user_prompt = f"问题：{question}\n\n"
            if context:
                user_prompt += f"【参考资料】：\n{context}"
            else:
                user_prompt += "【参考资料】：(无)"

            response = client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7,
            )
            return response.choices[0].message.content
        except Exception as exc:
            logger.error("LLM 生成失败: %s", exc)
            raise GenerationError(cause=exc) from exc
