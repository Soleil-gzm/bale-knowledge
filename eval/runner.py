"""评测执行器：对同一份 golden set 扫描阈值，输出可回归的指标报告。

关键设计：阈值过滤直接复用生产 RetrievalService.search_sync，
因此评测的是真实过滤逻辑，而不是另写一份。
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from backend.domain.models import SearchHit
from backend.services.retrieval import RetrievalService
from .backends import LexicalVectorStore
from .dataset import GoldenCase, GoldenSet, load_golden_set
from .metrics import mean, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from .policies import PolicyCase, compare_policies

DEFAULT_THRESHOLDS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def _fmt_threshold(value: float) -> str:
    """RRF 分在 0.01 量级，两位小数会显示成同一个值，需自适应精度。"""
    return f"{value:.2f}" if abs(value) >= 1 else f"{value:.3f}"


class StoreFactory(Protocol):
    def __call__(self) -> object: ...


@dataclass(frozen=True, slots=True)
class CaseResult:
    case: GoldenCase
    retrieved_chunk_ids: tuple[str, ...]
    scores: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ThresholdReport:
    threshold: float
    recall: float
    mrr: float
    precision: float
    ndcg: float
    answerable_hit_rate: float
    unanswerable_reject_rate: float
    refusal_accuracy: float

    @property
    def f1(self) -> float:
        if self.precision + self.recall == 0:
            return 0.0
        return 2 * self.precision * self.recall / (self.precision + self.recall)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    golden: GoldenSet
    backend_name: str
    k: int
    reports: tuple[ThresholdReport, ...]
    case_results: dict[float, tuple[CaseResult, ...]]
    notes: tuple[str, ...] = ()


def evaluate(
    golden: GoldenSet,
    store_factory: StoreFactory,
    *,
    k: int = 5,
    candidate_k: int = 20,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    backend_name: str = "unknown",
    notes: tuple[str, ...] = (),
) -> EvaluationResult:
    """对每个阈值重建 RetrievalService，跑全量用例并聚合指标。"""
    store = store_factory()
    store.clear(golden.namespace)
    store.add(list(golden.chunks), namespace=golden.namespace)

    reports: list[ThresholdReport] = []
    case_results: dict[float, tuple[CaseResult, ...]] = {}

    for threshold in thresholds:
        # max_results 放开到候选数：k 由下方 hits[:k] 控制，评测语义不随
        # 生产侧的 max_results 默认值漂移。
        service = RetrievalService(
            store, similarity_threshold=threshold, max_results=candidate_k
        )
        results = []
        for case in golden.cases:
            hits: list[SearchHit] = service.search_sync(
                case.query,
                namespace=golden.namespace,
                top_k=candidate_k,
            )
            results.append(
                CaseResult(
                    case=case,
                    retrieved_chunk_ids=tuple(
                        hit.chunk_id for hit in hits[:k] if hit.chunk_id is not None
                    ),
                    scores=tuple(hit.score for hit in hits),
                )
            )
        case_results[threshold] = tuple(results)
        reports.append(_aggregate(results, threshold, k))

    return EvaluationResult(
        golden=golden,
        backend_name=backend_name,
        k=k,
        reports=tuple(reports),
        case_results=case_results,
        notes=notes,
    )


def _aggregate(results: list[CaseResult], threshold: float, k: int) -> ThresholdReport:
    answerable = [r for r in results if not r.case.is_unanswerable]
    unanswerable = [r for r in results if r.case.is_unanswerable]

    def score(fn: Callable[[CaseResult], float], group: list[CaseResult]) -> float:
        return mean([fn(r) for r in group])

    answerable_hits = sum(bool(r.retrieved_chunk_ids) for r in answerable)
    unanswerable_rejects = sum(not r.retrieved_chunk_ids for r in unanswerable)
    total = len(results)

    return ThresholdReport(
        threshold=threshold,
        recall=score(lambda r: recall_at_k(r.retrieved_chunk_ids, r.case.relevant_chunk_ids, k), answerable),
        mrr=score(lambda r: reciprocal_rank(r.retrieved_chunk_ids, r.case.relevant_chunk_ids), answerable),
        precision=score(lambda r: precision_at_k(r.retrieved_chunk_ids, r.case.relevant_chunk_ids, k), answerable),
        ndcg=score(lambda r: ndcg_at_k(r.retrieved_chunk_ids, r.case.relevant_chunk_ids, k), answerable),
        answerable_hit_rate=answerable_hits / len(answerable) if answerable else 0.0,
        unanswerable_reject_rate=unanswerable_rejects / len(unanswerable) if unanswerable else 0.0,
        refusal_accuracy=(answerable_hits + unanswerable_rejects) / total if total else 0.0,
    )


def _policy_cases(result: EvaluationResult, threshold: float) -> tuple[float, list[PolicyCase]]:
    """取最接近目标阈值的评测结果，转成策略对比所需的最小结构。"""
    actual = min(result.case_results, key=lambda value: abs(value - threshold))
    cases = [
        PolicyCase(
            is_unanswerable=item.case.is_unanswerable,
            relevant_chunk_ids=item.case.relevant_chunk_ids,
            chunk_ids=item.retrieved_chunk_ids,
            scores=item.scores,
        )
        for item in result.case_results[actual]
    ]
    return actual, cases


def render_markdown(
    result: EvaluationResult,
    *,
    policy_threshold: float = 0.5,
    floors: tuple[float, ...] = (),
) -> str:
    """渲染为 Markdown 报告，含阈值扫描表与失败明细。"""
    golden = result.golden
    answerable = sum(not case.is_unanswerable for case in golden.cases)
    best = max(result.reports, key=lambda report: (report.f1, report.refusal_accuracy))

    lines = [
        "# Golden Set 检索评测报告",
        "",
        f"- 后端：`{result.backend_name}`",
        f"- 命名空间：`{golden.namespace}`",
        f"- 语料：{len(golden.chunks)} 块；用例：{len(golden.cases)} 条"
        f"（可回答 {answerable} / 超纲 {len(golden.cases) - answerable}）",
        f"- 评测位置：k={result.k}，候选数见运行参数",
        f"- 相关性判定：chunk_id 精确匹配；召回/排序指标仅统计可回答用例",
        *(f"- {note}" for note in result.notes),
        "",
        "## 阈值扫描",
        "",
        "| 阈值 | Recall@k | MRR@k | Precision@k | nDCG@k | F1@k | 应答率 | 拒答率 | 拒答准确率 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for report in result.reports:
        lines.append(
            f"| {_fmt_threshold(report.threshold)} | {report.recall:.3f} | {report.mrr:.3f} | "
            f"{report.precision:.3f} | {report.ndcg:.3f} | {report.f1:.3f} | "
            f"{report.answerable_hit_rate:.3f} | {report.unanswerable_reject_rate:.3f} | "
            f"{report.refusal_accuracy:.3f} |"
        )

    lines.extend(
        [
            "",
            f"F1 最高阈值：**{_fmt_threshold(best.threshold)}**（F1={best.f1:.3f}，"
            f"拒答准确率={best.refusal_accuracy:.3f}）。",
            "",
            "> 阈值越高越保守：超纲问题更易拒答，但可回答问题也可能被过滤。",
        ]
    )
    if "rerank" in result.backend_name:
        lines.append(
            "> 当前后端在召回后接了 Qwen3-Reranker 交叉编码器重排；`score` 是"
            "「能回答」概率，阈值口径与 COSINE 不可直接比较。"
        )
    elif result.backend_name == "lexical-tfidf":
        lines.append("> 当前后端为自实现 TF-IDF 词法 baseline，指标不代表真实向量召回质量。")
    elif result.backend_name == "milvus-bm25":
        lines.append(
            "> 当前后端为 Milvus 原生 BM25 稀疏检索；`score` 是引擎原始 distance，"
            "为负值且越接近 0 越相关，阈值口径与 TF-IDF/COSINE 不可比较。"
        )
    elif result.backend_name.startswith("milvus-hybrid-rrf"):
        lines.append(
            "> 当前后端为 dense + sparse 同集合、引擎内 RRFRanker 融合；"
            "`score` 是原始 RRF 排名分（约 1/(60+rank)），不是相似度，阈值需重扫。"
        )
    else:
        lines.append("> 当前后端为真实向量检索（milvus-lite + 本地 ollama embedding）。")

    if floors:
        actual_threshold, cases = _policy_cases(result, policy_threshold)
        reports = compare_policies(cases, k=result.k, floors=floors)
        lines.extend(
            [
                "",
                f"## 拒答策略对比（固定阈值 {_fmt_threshold(actual_threshold)}）",
                "",
                "| 策略 | 可回答被作答 | 超纲被拒答 | 拒答准确率 | 有效召回@k |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for report in reports:
            lines.append(
                f"| {report.name} | {report.answered_answerable:.3f} | "
                f"{report.rejected_unanswerable:.3f} | {report.refusal_accuracy:.3f} | "
                f"{report.effective_recall:.3f} |"
            )
        lines.extend(
            [
                "",
                "> 「有效召回」对未作答的可回答问题记 0，等价于「既作答又命中」的覆盖率。",
                "> 低分底线的作用是拦掉「过阈值但证据很弱」的命中；底线过高会连正确证据一起拒掉。",
            ]
        )

    lines.extend(["", f"## 失败明细（阈值 {_fmt_threshold(best.threshold)}）", ""])

    failures = [
        r
        for r in result.case_results[best.threshold]
        if (not r.case.is_unanswerable and not set(r.retrieved_chunk_ids) & r.case.relevant_chunk_ids)
        or (r.case.is_unanswerable and r.retrieved_chunk_ids)
    ]
    if not failures:
        lines.append("无失败用例。")
    else:
        for item in failures:
            expected = sorted(item.case.relevant_chunk_ids) or ["<应拒答>"]
            actual = list(item.retrieved_chunk_ids) or ["<已拒答>"]
            lines.append(
                f"- `{item.case.id}` [{item.case.category}] {item.case.query} "
                f"→ 期望 {expected}，实际 {actual}"
            )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 golden set 检索评测")
    parser.add_argument("--dataset", default="eval/fixtures/golden_set.json")
    parser.add_argument(
        "--backend",
        choices=("lexical", "bm25", "milvus", "ollama", "hybrid", "hybrid-milvus"),
        default="lexical",
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--thresholds", default=",".join(str(t) for t in DEFAULT_THRESHOLDS))
    parser.add_argument(
        "--policy-threshold",
        type=float,
        default=0.5,
        help="拒答策略对比所使用的固定检索阈值（默认生产值 0.5）",
    )
    parser.add_argument(
        "--abstain-floors",
        default="",
        help="低分底线候选，逗号分隔；留空则不输出策略对比",
    )
    parser.add_argument("--out", default=None, help="报告输出路径；不指定则打印到标准输出")
    parser.add_argument("--milvus-host", default=None)
    parser.add_argument("--milvus-port", default=None)
    parser.add_argument("--ollama-model", default="qwen3-embedding:0.6b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--db-path", default="eval/.milvus-db/eval.db")
    parser.add_argument("--bm25-db-path", default="eval/.milvus-db/bm25.db")
    parser.add_argument("--hybrid-db-path", default="eval/.milvus-db/hybrid.db")
    parser.add_argument(
        "--rerank-model",
        default=os.environ.get("RERANK_MODEL_PATH") or None,
        help=(
            "Qwen3-Reranker 本地目录（绝对路径）；提供则对候选做交叉编码器重排。"
            "未传时读 RERANK_MODEL_PATH，两者都为空则关闭重排"
        ),
    )
    parser.add_argument(
        "--recall-k", type=int, default=20, help="重排前的召回候选数"
    )
    parser.add_argument("--rerank-batch-size", type=int, default=8)
    parser.add_argument("--device", default=None, help="cuda / cpu；默认自动选择")
    parser.add_argument(
        "--query-rewrite",
        choices=("none", "llm", "doc2query", "both"),
        default="none",
        help="查询改写实验：llm=在线多查询改写，doc2query=离线伪问题扩索引，both=两者叠加；默认关闭",
    )
    parser.add_argument(
        "--rewrite-model",
        default="",
        help="改写所用的生成模型名（启用 --query-rewrite 时必填，按实际推理服务填写）",
    )
    args = parser.parse_args(argv)

    golden = load_golden_set(args.dataset)
    thresholds = tuple(float(value) for value in args.thresholds.split(",") if value.strip())
    floors = tuple(float(value) for value in args.abstain_floors.split(",") if value.strip())

    if args.backend == "milvus":
        from .backends import create_milvus_store

        factory: StoreFactory = lambda: create_milvus_store(
            args.milvus_host, args.milvus_port
        )
        backend_name = "milvus"
    elif args.backend == "bm25":
        from .backends import MilvusBM25Store

        factory = lambda: MilvusBM25Store(args.bm25_db_path)
        backend_name = MilvusBM25Store.name
    elif args.backend == "ollama":
        from .backends import OllamaMilvusStore

        factory: StoreFactory = lambda: OllamaMilvusStore(
            args.db_path, model=args.ollama_model, base_url=args.ollama_url
        )
        backend_name = "ollama-milvus-lite"
    elif args.backend in ("hybrid", "hybrid-milvus"):
        from .backends import MilvusHybridStore

        factory = lambda: MilvusHybridStore(
            args.hybrid_db_path, model=args.ollama_model, base_url=args.ollama_url
        )
        backend_name = MilvusHybridStore.name
    else:
        factory = LexicalVectorStore
        backend_name = LexicalVectorStore.name

    rewrite_notes: tuple[str, ...] = ()
    if args.query_rewrite != "none":
        if not args.rewrite_model:
            parser.error("--query-rewrite 启用时必须用 --rewrite-model 指定推理服务的模型名")
        from .query_rewrite import (
            OllamaPseudoQueryGenerator,
            OllamaQueryRewriter,
            PseudoQueryStore,
            QueryRewriteStore,
        )

        previous_factory = factory
        notes_parts: list[str] = []
        if args.query_rewrite in ("doc2query", "both"):
            generator = OllamaPseudoQueryGenerator(
                model=args.rewrite_model, base_url=args.ollama_url
            )
            factory = lambda base=previous_factory: PseudoQueryStore(base(), generator)
            previous_factory = factory
            notes_parts.append(
                f"查询改写：doc2query 索引扩展（`{args.rewrite_model}`，每块最多 4 条伪问题）"
            )
        if args.query_rewrite in ("llm", "both"):
            rewriter = OllamaQueryRewriter(
                golden.chunks,
                model=args.rewrite_model,
                base_url=args.ollama_url,
            )
            factory = lambda base=previous_factory: QueryRewriteStore(base(), rewriter)
            notes_parts.append(
                f"查询改写：在线 LLM 多查询（`{args.rewrite_model}`，原问题 + 2 条改写，max-score 融合）"
            )
        rewrite_notes = tuple(notes_parts)
        backend_name = f"{backend_name}+{args.query_rewrite}"

    reranker = None
    if args.rerank_model:
        from backend.adapters.qwen_reranker import QwenReranker
        from .backends import RerankVectorStore

        reranker = QwenReranker(
            args.rerank_model,
            device=args.device,
            batch_size=args.rerank_batch_size,
        )
        base_factory = factory
        factory = lambda: RerankVectorStore(
            base_factory(), reranker, recall_k=args.recall_k
        )
        backend_name = f"{backend_name}+rerank"

    result = evaluate(
        golden,
        factory,
        k=args.k,
        candidate_k=args.candidate_k,
        thresholds=thresholds,
        backend_name=backend_name,
        notes=rewrite_notes
        + (
            (f"重排模型：`{args.rerank_model}`（召回候选 {args.recall_k}）",)
            if args.rerank_model
            else ()
        ),
    )
    report = render_markdown(
        result, policy_threshold=args.policy_threshold, floors=floors
    )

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
