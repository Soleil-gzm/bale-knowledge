"""Office 适配器测试：用最小 OOXML 夹具验证真实解析，不依赖外部文件。"""

import zipfile

import pytest

from backend.adapters.office_documents import load_docx, load_xlsx


def _write_minimal_docx(path, text):
    """docx2txt 只要求 zip 内有 word/document.xml，按 w:t 抽文本。"""
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", document)


def test_load_docx_extracts_paragraph_text(tmp_path):
    path = tmp_path / "guide.docx"
    _write_minimal_docx(path, "上传支持 docx 与 xlsx")

    documents = load_docx(path)

    assert len(documents) == 1
    assert "上传支持 docx 与 xlsx" in documents[0].page_content
    assert documents[0].metadata["file_type"] == "docx"


def test_load_docx_returns_empty_for_blank_document(tmp_path):
    path = tmp_path / "blank.docx"
    _write_minimal_docx(path, "")

    assert load_docx(path) == []


def test_load_xlsx_splits_sheets_and_skips_empty_rows(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "matrix.xlsx"

    workbook = openpyxl.Workbook()
    first = workbook.active
    first.title = "接口"
    first.append(["接口", "方法"])
    first.append(["query", "POST"])
    first.append([None, None])
    second = workbook.create_sheet("备注")
    second.append(["仅内部可见"])
    workbook.save(path)

    documents = load_xlsx(path)

    assert len(documents) == 2
    assert documents[0].page_content.splitlines() == [
        "[工作表: 接口]",
        "接口\t方法",
        "query\tPOST",
    ]
    assert documents[1].page_content == "[工作表: 备注]\n仅内部可见"
    assert documents[0].metadata["file_type"] == "xlsx"


def test_load_xlsx_single_sheet_has_no_label(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "single.xlsx"

    workbook = openpyxl.Workbook()
    workbook.active.append(["只有一张表"])
    workbook.save(path)

    assert load_xlsx(path)[0].page_content == "只有一张表"
