"""文档加载与切分：纯本地链路，不需要 Embedding 或 Milvus 连接。"""

from reportlab.pdfgen.canvas import Canvas

from backend.adapters.documents import LangChainDocumentProcessor


def make_processor() -> LangChainDocumentProcessor:
    return LangChainDocumentProcessor(chunk_size=80, chunk_overlap=10)


def test_txt_ingestion_loads_splits_and_injects_locators(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Bale Knowledge 文档入库。\n" * 8, encoding="utf-8")

    chunks = make_processor().load_and_split(str(path))

    assert len(chunks) > 1
    assert "Bale Knowledge" in chunks[0].content
    assert chunks[0].metadata["source"] == str(path)
    assert chunks[0].metadata["document_id"]
    assert chunks[0].metadata["chunk_id"].endswith(":0000")


def test_pdf_ingestion_extracts_text(tmp_path):
    path = tmp_path / "report.pdf"
    canvas = Canvas(str(path))
    canvas.drawString(72, 720, "Bale Knowledge PDF smoke test")
    canvas.save()

    chunks = make_processor().load_and_split(str(path))

    assert chunks
    assert "Bale Knowledge PDF smoke test" in chunks[0].content
