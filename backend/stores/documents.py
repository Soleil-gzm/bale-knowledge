"""文档元数据与入库任务的 SQLite 持久化。

设计原则（来自历史教训）：
1. 所有状态变更收敛到少数写函数（insert_document / update_document /
   insert_task / update_task），每个写操作末尾必定 commit。
2. 线程安全：每个连接在写操作期间加锁，避免 Worker 线程与
   Flask 请求线程并发写损坏数据库。
3. 不引入 SQLAlchemy 等 ORM：SQLite + 原生 SQL 对当前规模足够。
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "backend/metadata.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    uploaded_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_namespace ON documents(namespace);
CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    file_name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
"""

# 任务状态机：pending -> processing -> completed / failed
TASK_PENDING = "pending"
TASK_PROCESSING = "processing"
TASK_COMPLETED = "completed"
TASK_FAILED = "failed"

# 文档状态
DOC_ACTIVE = "active"
DOC_DELETED = "deleted"


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    namespace: str
    file_name: str
    file_hash: str
    chunk_count: int
    status: str
    uploaded_at: float


@dataclass(frozen=True)
class TaskRecord:
    id: str
    namespace: str
    file_name: str
    status: str
    chunk_count: int
    error: str | None
    created_at: float


class MetadataStore:
    """SQLite 持久化：文档档案 + 入库任务队列。"""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA)

    # --- 文档档案 -------------------------------------------------------

    def find_by_hash(self, file_hash: str, *, namespace: str) -> DocumentRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ? AND namespace = ? AND status = ?",
                (file_hash, namespace, DOC_ACTIVE),
            ).fetchone()
            return self._row_to_document(row) if row else None

    def insert_document(
        self,
        *,
        namespace: str,
        file_name: str,
        file_hash: str,
        chunk_count: int,
    ) -> DocumentRecord:
        doc_id = uuid.uuid4().hex[:16]
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO documents (id, namespace, file_name, file_hash, chunk_count, status, uploaded_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (doc_id, namespace, file_name, file_hash, chunk_count, DOC_ACTIVE, now, now),
            )
        return DocumentRecord(
            id=doc_id,
            namespace=namespace,
            file_name=file_name,
            file_hash=file_hash,
            chunk_count=chunk_count,
            status=DOC_ACTIVE,
            uploaded_at=now,
        )

    def list_documents(self, *, namespace: str) -> list[DocumentRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE namespace = ? AND status = ? ORDER BY uploaded_at DESC",
                (namespace, DOC_ACTIVE),
            ).fetchall()
            return [self._row_to_document(r) for r in rows]

    def mark_document_deleted(self, doc_id: str) -> bool:
        now = time.time()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE documents SET status = ?, updated_at = ? WHERE id = ? AND status = ?",
                (DOC_DELETED, now, doc_id, DOC_ACTIVE),
            )
            return cur.rowcount > 0

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=row["id"],
            namespace=row["namespace"],
            file_name=row["file_name"],
            file_hash=row["file_hash"],
            chunk_count=row["chunk_count"],
            status=row["status"],
            uploaded_at=row["uploaded_at"],
        )

    # --- 任务队列 -------------------------------------------------------

    def create_task(self, *, namespace: str, file_name: str) -> TaskRecord:
        task_id = uuid.uuid4().hex[:16]
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO tasks (id, namespace, file_name, status, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (task_id, namespace, file_name, TASK_PENDING, now, now),
            )
        return TaskRecord(
            id=task_id,
            namespace=namespace,
            file_name=file_name,
            status=TASK_PENDING,
            chunk_count=0,
            error=None,
            created_at=now,
        )

    def get_task(self, task_id: str) -> TaskRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None:
                return None
            return TaskRecord(
                id=row["id"],
                namespace=row["namespace"],
                file_name=row["file_name"],
                status=row["status"],
                chunk_count=row["chunk_count"],
                error=row["error"],
                created_at=row["created_at"],
            )

    def update_task_status(
        self,
        task_id: str,
        *,
        status: str,
        chunk_count: int = 0,
        error: str | None = None,
    ) -> None:
        """状态迁移时统一写：pending -> processing -> completed / failed。"""
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE tasks SET status = ?, chunk_count = ?, error = ?, updated_at = ?"
                " WHERE id = ?",
                (status, chunk_count, error, now, task_id),
            )

    def next_pending_task(self) -> TaskRecord | None:
        """Worker 轮询：取一条 pending 任务并标记为 processing。"""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE status = ? ORDER BY created_at ASC LIMIT 1",
                (TASK_PENDING,),
            ).fetchone()
            if row is None:
                return None
            now = time.time()
            conn.execute(
                "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?",
                (TASK_PROCESSING, now, row["id"]),
            )
            return TaskRecord(
                id=row["id"],
                namespace=row["namespace"],
                file_name=row["file_name"],
                status=TASK_PROCESSING,
                chunk_count=row["chunk_count"],
                error=row["error"],
                created_at=row["created_at"],
            )
