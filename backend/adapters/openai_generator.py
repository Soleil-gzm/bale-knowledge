"""OpenAI-compatible 答案生成适配器。"""

import logging
import os

from backend.domain.errors import GenerationError

logger = logging.getLogger(__name__)


class OpenAICompatibleGenerator:
    def generate(self, question: str, context: str) -> str:
        try:
            from openai import OpenAI

            api_key = os.environ.get("DASHSCOPE_API_KEY", "")
            base_url = os.environ.get(
                "LLM_BASE_URL",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
            model_name = os.environ.get("LLM_MODEL", "qwen-plus")
            client = OpenAI(api_key=api_key, base_url=base_url)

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
                model=model_name,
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
