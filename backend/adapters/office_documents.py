"""Office 文档解析：只处理 OOXML（.docx / .xlsx）。

不引入 ``unstructured``——它需要额外的系统级依赖（libreoffice、pandoc 等），
与本项目「默认安装即可跑」的定位冲突。旧版二进制格式（.doc / .xls）无法
用纯 Python 可靠解析，由上传层直接拒绝，提示另存为 OOXML。
"""

from __future__ import annotations

from pathlib import Path


def load_docx(file_path: str | Path) -> list:
    """按段落/表格顺序抽取 .docx 文本，整篇作为一个 Document。"""
    from langchain_core.documents import Document

    try:
        import docx2txt
    except ImportError as exc:  # pragma: no cover - 依赖已在 requirements 声明
        raise RuntimeError("解析 .docx 需要 docx2txt，请先安装 requirements.txt") from exc

    text = docx2txt.process(str(file_path)).strip()
    if not text:
        return []
    return [Document(page_content=text, metadata={"file_type": "docx"})]


def load_xlsx(file_path: str | Path) -> list:
    """每个工作表抽取为一个 Document，空行跳过，单元格以制表符分隔。

    工作表名写进正文而不是 metadata：Milvus 集合的字段集合由首次写入决定，
    后加的自定义 metadata 键会被静默丢弃，正文才是可靠的载体。
    """
    from langchain_core.documents import Document

    try:
        from openpyxl import load_workbook
    except ImportError as exc:  # pragma: no cover - 依赖已在 requirements 声明
        raise RuntimeError("解析 .xlsx 需要 openpyxl，请先安装 requirements.txt") from exc

    workbook = load_workbook(filename=str(file_path), read_only=True, data_only=True)
    try:
        sheets = list(workbook.worksheets)
        label_sheets = len(sheets) > 1
        documents = []
        for sheet in sheets:
            lines = []
            for row in sheet.iter_rows(values_only=True):
                cells = ["" if value is None else str(value).strip() for value in row]
                if any(cells):
                    lines.append("\t".join(cells).rstrip())
            if not lines:
                continue
            body = "\n".join(lines)
            content = f"[工作表: {sheet.title}]\n{body}" if label_sheets else body
            documents.append(Document(page_content=content, metadata={"file_type": "xlsx"}))
        return documents
    finally:
        workbook.close()
