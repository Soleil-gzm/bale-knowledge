"""异步入库 Worker：后台线程轮询任务表，串行处理 pending 任务。

设计选择：
- 不引入 Celery/RQ：当前规模单线程轮询足够，避免新依赖。
- 串行处理：避免并发 Embedding 调用打爆本地推理服务。
- 临时文件路径随任务记录：上传时立即写盘，Worker 再读盘处理。
- 状态机收敛：所有状态变更走 MetadataStore.update_task_status。
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from pathlib import Path

from backend.services.ingestion import IngestionService
from backend.stores.documents import (
    MetadataStore,
    TASK_COMPLETED,
    TASK_FAILED,
)

logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = 1.0


class IngestionWorker:
    """后台 Worker：从 MetadataStore 取 pending 任务并执行入库。"""

    def __init__(
        self,
        *,
        metadata: MetadataStore,
        ingestion: IngestionService,
        poll_interval: float = POLL_INTERVAL_SECONDS,
    ) -> None:
        self.metadata = metadata
        self.ingestion = ingestion
        self.poll_interval = poll_interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="ingestion-worker", daemon=True
        )
        self._thread.start()
        logger.info("入库 Worker 已启动，轮询间隔 %.1fs", self.poll_interval)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                task = self.metadata.next_pending_task()
                if task is None:
                    self._stop.wait(self.poll_interval)
                    continue
                self._process_task(task.id, task.namespace, task.file_name)
            except Exception:
                logger.exception("入库 Worker 主循环异常")
                self._stop.wait(self.poll_interval)

    def _process_task(self, task_id: str, namespace: str, temp_path: str) -> None:
        """执行单个任务：文件 hash 去重 → 入库 → 写文档档案。"""
        logger.info("开始处理任务 %s（命名空间 %s）", task_id, namespace)
        try:
            if not Path(temp_path).exists():
                raise FileNotFoundError(f"临时文件已不存在: {temp_path}")

            file_hash = self._hash_file(temp_path)

            # 同命名空间下重复文件去重：已有档案则直接完成，不再重复入库。
            existing = self.metadata.find_by_hash(file_hash, namespace=namespace)
            if existing is not None:
                logger.info(
                    "任务 %s 命中已有文档 %s，跳过量入库", task_id, existing.id
                )
                self.metadata.update_task_status(
                    task_id, status=TASK_COMPLETED, chunk_count=existing.chunk_count
                )
                return

            chunk_count = self.ingestion.ingest_file(
                temp_path, namespace=namespace, source_name=Path(temp_path).name
            )

            if chunk_count <= 0:
                raise RuntimeError("入库块数为 0")

            self.metadata.insert_document(
                namespace=namespace,
                file_name=Path(temp_path).name,
                file_hash=file_hash,
                chunk_count=chunk_count,
            )
            self.metadata.update_task_status(
                task_id, status=TASK_COMPLETED, chunk_count=chunk_count
            )
            logger.info("任务 %s 完成，写入 %d 块", task_id, chunk_count)
        except Exception as exc:
            logger.exception("任务 %s 失败", task_id)
            self.metadata.update_task_status(
                task_id, status=TASK_FAILED, error=str(exc)[:500]
            )
        finally:
            # 临时文件无论成败都清理，避免堆积。
            try:
                if Path(temp_path).exists():
                    Path(temp_path).unlink()
            except OSError:
                pass

    @staticmethod
    def _hash_file(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
