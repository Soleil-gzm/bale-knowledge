"""同集同 k 的排序指标对照，只看「不过滤」时的召回与失败用例。

不同后端的 score 尺度不可比（TF-IDF 余弦、BM25 负分、RRF 排名分），因此
这里**不对比阈值与拒答率**，只回答「换后端后排序变好还是变差」。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

from .backends import LexicalVectorStore, MilvusBM25Store, MilvusHybridStore, OllamaMilvusStore
from .dataset import load_golden_set
from .metrics import mean, ndcg_at_k, recall_at_k, reciprocal_rank
from .runner import EvaluationResult, evaluate

_BACKENDS = ("lexical", "bm25", "ollama", "hybrid", "hybrid-milvus")


def _factory(name: str, args: argparse.Namespace) -> Callable[[], object]:
    if name == "lexical":
        return LexicalVectorStore
    if name == "bm25":
        return lambda: MilvusBM25Store(args.bm25_db_path)
    if name == "ollama":
        return lambda: OllamaMilvusStore(
            args.db_path, model=args.ollama_model, base_url=args.ollama_url
        )
    if name in ("hybrid", "hybrid-milvus"):
        return lambda: MilvusHybridStore(
            args.hybrid_db_path, model=args.ollama_model, base_url=args.ollama_url
        )
    raise ValueError(f"未知评测后端: {name}")


def _ranking(result: EvaluationResult, threshold: float, k: int) -> dict[str, float]:
    answerable = [
        item
        for item in result.case_results[threshold]
        if not item.case.is_unanswerable
    ]
    return {
        "Recall@k": mean(
            [recall_at_k(item.retrieved_chunk_ids, item.case.relevant_chunk_ids, k) for item in answerable]
        ),
        "MRR@k": mean(
            [reciprocal_rank(item.retrieved_chunk_ids, item.case.relevant_chunk_ids) for item in answerable]
        ),
        "nDCG@k": mean(
            [ndcg_at_k(item.retrieved_chunk_ids, item.case.relevant_chunk_ids, k) for item in answerable]
        ),
        "命中率": mean([1.0 if item.retrieved_chunk_ids else 0.0 for item in answerable]),
    }


def _failures(result: EvaluationResult, threshold: float) -> set[str]:
    failures = set()
    for item in result.case_results[threshold]:
        hit = bool(set(item.retrieved_chunk_ids) & item.case.relevant_chunk_ids)
        if item.case.is_unanswerable:
            if item.retrieved_chunk_ids:
                failures.add(item.case.id)
        elif not hit:
            failures.add(item.case.id)
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="对比两个评测后端的排序质量（不做阈值对比）")
    parser.add_argument("--left", default="lexical", choices=_BACKENDS)
    parser.add_argument("--right", default="bm25", choices=_BACKENDS)
    parser.add_argument("--left-threshold", type=float, default=0.0)
    parser.add_argument("--right-threshold", type=float, default=-1e9)
    parser.add_argument("--dataset", default="eval/fixtures/golden_set.json")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--db-path", default="eval/.milvus-db/eval.db")
    parser.add_argument("--bm25-db-path", default="eval/.milvus-db/bm25.db")
    parser.add_argument("--hybrid-db-path", default="eval/.milvus-db/hybrid.db")
    parser.add_argument("--ollama-model", default="qwen3-embedding:0.6b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--out", default=None, help="报告输出路径；不指定则打印到标准输出")
    args = parser.parse_args(argv)

    golden = load_golden_set(args.dataset)
    results = []
    for name, threshold in (
        (args.left, args.left_threshold),
        (args.right, args.right_threshold),
    ):
        results.append(
            evaluate(
                golden,
                _factory(name, args),
                k=args.k,
                candidate_k=args.candidate_k,
                thresholds=(threshold,),
                backend_name=name,
            )
        )
    left, right = results
    left_metrics = _ranking(left, args.left_threshold, args.k)
    right_metrics = _ranking(right, args.right_threshold, args.k)
    left_failures = _failures(left, args.left_threshold)
    right_failures = _failures(right, args.right_threshold)

    names = {"lexical": "自实现 TF-IDF", "bm25": "Milvus 原生 BM25",
             "ollama": "单路向量", "hybrid": "引擎内 RRF 混合", "hybrid-milvus": "引擎内 RRF 混合"}
    lines = [
        "# 检索后端排序对照",
        "",
        f"- 左侧：`{args.left}`（{names[args.left]}，不过滤阈值 {args.left_threshold}）",
        f"- 右侧：`{args.right}`（{names[args.right]}，不过滤阈值 {args.right_threshold}）",
        f"- 数据集：`{args.dataset}`；k={args.k}，候选数={args.candidate_k}",
        "",
        "> 只比较排序指标与失败用例。两侧 score 尺度不同，阈值和拒答率**不可横向比较**。",
        "",
        "## 排序指标（仅可回答问题）",
        "",
        "| 指标 | 左侧 | 右侧 | 差值（右-左） |",
        "| --- | --- | --- | --- |",
    ]
    for key in left_metrics:
        delta = right_metrics[key] - left_metrics[key]
        lines.append(
            f"| {key} | {left_metrics[key]:.3f} | {right_metrics[key]:.3f} | {delta:+.3f} |"
        )

    lines.extend(
        [
            "",
            "## 失败用例差异",
            "",
            f"- 仅左侧失败：{sorted(left_failures - right_failures) or ['无']}",
            f"- 仅右侧失败：{sorted(right_failures - left_failures) or ['无']}",
            f"- 双方均失败：{sorted(left_failures & right_failures) or ['无']}",
            "",
        ]
    )
    report = "\n".join(lines)
    if args.out:
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")
        print(f"报告已写入 {output}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
