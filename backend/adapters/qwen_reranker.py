"""Qwen3-Reranker 交叉编码器适配器。

与 embedding 检索的区别：embedding 把 query 和 document 分别编码成向量再算
相似度（双塔，分数只反映「语义像不像」）；reranker 把两者拼进同一个序列做
一次前向，直接判断「这段文档能不能回答这个问题」，因此能压掉「术语重合但
答非所问」的候选。

模型是 Qwen3-Reranker 系列（0.6B / 4B），输出 yes/no 的归一化概率，范围
``[0, 1]``，越高越相关。依赖 ``torch`` 与 ``transformers``，权重需预先下载
到本地目录（本项目默认 ``E:/models/Qwen3-Reranker-0.6B``），不走 ollama：
ollama 目前只有 embedding 接口，没有 rerank 端点，也没有官方 reranker 模型。
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"


class QwenReranker:
    """用 Qwen3-Reranker 对 (query, document) 成对打分。

    典型用法是「召回 N 条候选 → 重排 → 取 top_k」，因此 ``score`` 一次接收
    多条文档并批量前向，避免逐条调用。
    """

    def __init__(
        self,
        model_path: str,
        *,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 1024,
        instruction: str = DEFAULT_INSTRUCTION,
    ) -> None:
        # 先校验路径，再 import torch：路径写错时给出明确提示，而不是让
        # transformers 把字符串当成 HuggingFace repo id 去联网。
        directory = Path(model_path)
        if not directory.is_dir():
            raise FileNotFoundError(
                f"重排模型目录不存在：{model_path}。请传本地权重目录的绝对路径"
                "（例如 E:/models/Qwen3-Reranker-0.6B），不要传 repo id。"
            )

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging as hf_logging

        # 加载 0.6B 权重会刷几百行进度条，评测输出里没有价值。
        hf_logging.disable_progress_bar()

        self._torch = torch
        self.model_path = model_path
        self.batch_size = batch_size
        self.max_length = max_length
        self.instruction = instruction
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # padding_side 必须是 left：官方脚本从序列最后一个位置取 yes/no logits，
        # 右侧 padding 会让最后一位落到 pad token 上。
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = (
            torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        )
        self.model = self._load(model_path, dtype).eval().to(self.device)

        self._true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self._false_id = self.tokenizer.convert_tokens_to_ids("no")

    def _load(self, model_path: str, dtype: object):
        from transformers import AutoModelForCausalLM

        try:
            # transformers 5.x 用 dtype，4.x 用 torch_dtype。
            return AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
        except TypeError:
            return AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)

    def _format(self, query: str, document: str) -> str:
        return (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and "
            'the Instruct provided. Note that the answer can only be "yes" or "no".'
            "<|im_end|>\n<|im_start|>user\n"
            f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {document}"
            "<|im_end|>\n<|im_start|>assistant\n"
        )

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """返回每条文档的「能回答」概率，顺序与输入一致。"""
        if not documents:
            return []

        torch = self._torch
        scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(documents), self.batch_size):
                batch = documents[start : start + self.batch_size]
                texts = [self._format(query, document) for document in batch]
                inputs = self.tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)

                logits = self.model(**inputs).logits[:, -1, :]
                # 只在 yes / no 两个 token 上做二分类，取 yes 的概率。
                pair = torch.stack(
                    [logits[:, self._false_id], logits[:, self._true_id]], dim=1
                )
                probs = torch.log_softmax(pair.float(), dim=1)[:, 1].exp()
                scores.extend(float(value) for value in probs.tolist())
        return scores
