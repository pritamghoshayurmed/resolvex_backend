from io import BytesIO
from unittest.mock import MagicMock, patch

import openpyxl
import pytest
from docx import Document as DocxDocument

from rag.exceptions import DocumentParseError, UnsupportedFileTypeError
from rag.loaders import DocumentLoaderFactory, ExcelLoader
from rag.schemas import LoadedSection
from rag.splitters import RecursiveTextSplitter


def _build_minimal_pdf(text: str) -> bytes:
    """Build a valid single-page PDF containing the given ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    buffer = BytesIO()
    buffer.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buffer.tell())
        buffer.write(obj)

    xref_pos = buffer.tell()
    buffer.write(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buffer.write(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buffer.write(f"{offset:010d} 00000 n \n".encode("latin-1"))

    buffer.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return buffer.getvalue()


def _build_docx_bytes() -> bytes:
    doc = DocxDocument()
    doc.add_paragraph("Return Policy Overview")
    doc.add_paragraph("Items may be returned within 30 days.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Tier"
    table.cell(0, 1).text = "Window"
    table.cell(1, 0).text = "Pro"
    table.cell(1, 1).text = "60 days"

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _build_xlsx_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Plans"
    ws1.append(["Plan", "Price", "Seats"])
    ws1.append(["Starter", 29, 3])
    ws1.append(["Growth", 99, 10])

    ws2 = wb.create_sheet("EmptySheet")
    ws2.append([None, None])

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_loader_factory_supports_expected_extensions_only() -> None:
    factory = DocumentLoaderFactory()
    assert factory.supports("manual.pdf")
    assert factory.supports("faq.docx")
    assert factory.supports("pricing.xlsx")
    assert factory.supports("legacy.xls")
    assert factory.supports("notes.txt")
    assert factory.supports("upload", mime_type="application/pdf")

    assert not factory.supports("legacy.doc")
    assert not factory.supports("photo.png")
    with pytest.raises(UnsupportedFileTypeError):
        factory.get_loader("legacy.doc")


def test_text_loader_utf8_and_cp1252_and_empty_error() -> None:
    factory = DocumentLoaderFactory()

    source_type, sections = factory.load(b"Hello ResolveX\nSecond line", "notes.txt")
    assert source_type == "txt"
    assert len(sections) == 1
    assert "Hello ResolveX" in sections[0].text

    _, cp_sections = factory.load("Price: €50".encode("cp1252"), "prices.txt")
    assert "€50" in cp_sections[0].text

    with pytest.raises(DocumentParseError):
        factory.load(b"   \n  ", "blank.txt")


def test_pdf_loader_extracts_page_text_and_metadata() -> None:
    factory = DocumentLoaderFactory()
    pdf_bytes = _build_minimal_pdf("ResolveX Warranty Guide")

    source_type, sections = factory.load(pdf_bytes, "warranty.pdf")
    assert source_type == "pdf"
    assert len(sections) == 1
    assert "ResolveX Warranty Guide" in sections[0].text
    assert sections[0].metadata["page"] == 1

    with pytest.raises(DocumentParseError):
        factory.load(b"not a pdf", "broken.pdf")


def test_docx_loader_extracts_paragraphs_and_tables() -> None:
    factory = DocumentLoaderFactory()
    docx_bytes = _build_docx_bytes()

    source_type, sections = factory.load(docx_bytes, "policy.docx")
    assert source_type == "docx"
    assert len(sections) == 1
    text = sections[0].text
    assert "Return Policy Overview" in text
    assert "Tier | Window" in text
    assert "Pro | 60 days" in text


def test_excel_loader_xlsx_formats_headers_and_skips_blank_sheets() -> None:
    factory = DocumentLoaderFactory()
    xlsx_bytes = _build_xlsx_bytes()

    source_type, sections = factory.load(xlsx_bytes, "pricing.xlsx")
    assert source_type == "excel"
    assert len(sections) == 1
    assert sections[0].metadata["sheet"] == "Plans"
    assert "Plan: Starter | Price: 29 | Seats: 3" in sections[0].text
    assert "Plan: Growth | Price: 99 | Seats: 10" in sections[0].text


def test_excel_loader_xls_reads_sheets_and_rejects_corrupt_bytes() -> None:
    fake_sheet = MagicMock()
    fake_sheet.nrows = 2
    fake_sheet.row_values.side_effect = [["SKU", "Stock"], ["CNC-100", 12.0]]

    fake_book = MagicMock()
    fake_book.sheet_names.return_value = ["Inventory"]
    fake_book.sheet_by_name.return_value = fake_sheet

    loader = ExcelLoader()
    with patch("rag.loaders.xlrd.open_workbook", return_value=fake_book):
        sections = loader.load(b"fake-xls-bytes", "inventory.xls")

    assert len(sections) == 1
    assert sections[0].metadata["sheet"] == "Inventory"
    assert "SKU: CNC-100 | Stock: 12" in sections[0].text

    with pytest.raises(DocumentParseError):
        loader.load(b"not-an-xls", "corrupt.xls")


def test_recursive_text_splitter_bounds_overlap_and_metadata() -> None:
    splitter = RecursiveTextSplitter(chunk_size=60, chunk_overlap=15)
    sections = [
        LoadedSection(
            text=(
                "Paragraph one introduces the refund policy.\n\n"
                "Paragraph two explains shipping timelines clearly.\n\n"
                "Paragraph three covers international duties and taxes."
            ),
            metadata={"filename": "faq.pdf", "page": 2},
        )
    ]

    chunks = splitter.split(sections)
    assert len(chunks) >= 2
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert len(chunk.text) <= 60
        assert chunk.metadata["filename"] == "faq.pdf"
        assert chunk.metadata["page"] == 2
        assert chunk.metadata["chunk_index"] == idx


def test_recursive_text_splitter_hard_splits_long_unbroken_token() -> None:
    splitter = RecursiveTextSplitter(chunk_size=20, chunk_overlap=5)
    chunks = splitter.split([LoadedSection(text="A" * 45, metadata={"filename": "long.txt"})])

    assert [len(c.text) for c in chunks] == [20, 20, 15]
    assert chunks[0].text == "A" * 20
    assert chunks[1].text == "A" * 20
    assert chunks[2].text == "A" * 15


def test_recursive_text_splitter_validates_arguments() -> None:
    with pytest.raises(ValueError):
        RecursiveTextSplitter(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        RecursiveTextSplitter(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        RecursiveTextSplitter(chunk_size=100, chunk_overlap=-1)
