from abc import ABC, abstractmethod
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from typing import Any, ClassVar

import openpyxl
import xlrd
from docx import Document as DocxDocument
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from rag.exceptions import DocumentParseError, UnsupportedFileTypeError
from rag.schemas import LoadedSection


class BaseDocumentLoader(ABC):
    """Abstract base class for parsing raw document bytes into text sections."""

    source_type: str = "unknown"
    supported_extensions: tuple[str, ...] = ()

    @abstractmethod
    def load(self, data: bytes, filename: str) -> list[LoadedSection]:
        """Parse raw bytes and return non-empty extracted sections."""

    @staticmethod
    def _validate_non_empty_bytes(data: bytes, filename: str) -> None:
        if not data:
            raise DocumentParseError(f"File '{filename}' is empty.")

    @staticmethod
    def _require_non_empty_sections(
        sections: list[LoadedSection],
        filename: str,
    ) -> list[LoadedSection]:
        if not sections:
            raise DocumentParseError(f"No extractable text found in '{filename}'.")
        return sections


class TextLoader(BaseDocumentLoader):
    """Loader for plain UTF-8 / Latin-1 text files (.txt)."""

    source_type = "txt"
    supported_extensions = (".txt",)

    def load(self, data: bytes, filename: str) -> list[LoadedSection]:
        self._validate_non_empty_bytes(data, filename)
        text = self._decode_text(data).strip()
        if not text:
            raise DocumentParseError(f"No extractable text found in '{filename}'.")
        return [LoadedSection(text=text, metadata={"filename": filename})]

    @staticmethod
    def _decode_text(data: bytes) -> str:
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        return data.decode("utf-8", errors="replace")


class PdfLoader(BaseDocumentLoader):
    """Loader for PDF files (.pdf) extracting text page by page."""

    source_type = "pdf"
    supported_extensions = (".pdf",)

    def load(self, data: bytes, filename: str) -> list[LoadedSection]:
        self._validate_non_empty_bytes(data, filename)
        try:
            reader = PdfReader(BytesIO(data))
        except (PdfReadError, ValueError, OSError) as exc:
            raise DocumentParseError(f"Failed to read PDF '{filename}': {exc}") from exc

        sections: list[LoadedSection] = []
        for page_num, page in enumerate(reader.pages, start=1):
            try:
                page_text = (page.extract_text() or "").strip()
            except Exception as exc:
                raise DocumentParseError(
                    f"Failed to extract text from page {page_num} of '{filename}': {exc}"
                ) from exc
            if page_text:
                sections.append(
                    LoadedSection(
                        text=page_text,
                        metadata={"filename": filename, "page": page_num},
                    )
                )

        return self._require_non_empty_sections(sections, filename)


class DocxLoader(BaseDocumentLoader):
    """Loader for Word OpenXML files (.docx), including paragraphs and tables."""

    source_type = "docx"
    supported_extensions = (".docx",)

    def load(self, data: bytes, filename: str) -> list[LoadedSection]:
        self._validate_non_empty_bytes(data, filename)
        try:
            doc = DocxDocument(BytesIO(data))
        except Exception as exc:
            raise DocumentParseError(f"Failed to read DOCX '{filename}': {exc}") from exc

        blocks: list[str] = []
        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if text:
                blocks.append(text)

        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    blocks.append(" | ".join(cells))

        combined = "\n".join(blocks).strip()
        if not combined:
            raise DocumentParseError(f"No extractable text found in '{filename}'.")

        return [LoadedSection(text=combined, metadata={"filename": filename})]


class ExcelLoader(BaseDocumentLoader):
    """Loader for Excel workbooks (.xlsx and .xls), emitting one section per sheet."""

    source_type = "excel"
    supported_extensions = (".xlsx", ".xls")

    def load(self, data: bytes, filename: str) -> list[LoadedSection]:
        self._validate_non_empty_bytes(data, filename)
        ext = Path(filename).suffix.lower()

        if ext == ".xls":
            sheets = self._read_xls(data, filename)
        else:
            sheets = self._read_xlsx(data, filename)

        sections: list[LoadedSection] = []
        for sheet_name, rows in sheets:
            formatted = self._format_sheet_rows(rows)
            if formatted:
                sections.append(
                    LoadedSection(
                        text=formatted,
                        metadata={"filename": filename, "sheet": sheet_name},
                    )
                )

        return self._require_non_empty_sections(sections, filename)

    @staticmethod
    def _read_xlsx(data: bytes, filename: str) -> list[tuple[str, list[list[Any]]]]:
        try:
            workbook = openpyxl.load_workbook(BytesIO(data), read_only=True, data_only=True)
        except Exception as exc:
            raise DocumentParseError(f"Failed to read XLSX '{filename}': {exc}") from exc

        try:
            sheets: list[tuple[str, list[list[Any]]]] = []
            for sheet_name in workbook.sheetnames:
                worksheet = workbook[sheet_name]
                rows = [list(row) for row in worksheet.iter_rows(values_only=True)]
                sheets.append((sheet_name, rows))
            return sheets
        finally:
            workbook.close()

    @staticmethod
    def _read_xls(data: bytes, filename: str) -> list[tuple[str, list[list[Any]]]]:
        try:
            workbook = xlrd.open_workbook(file_contents=data)
        except Exception as exc:
            raise DocumentParseError(f"Failed to read XLS '{filename}': {exc}") from exc

        sheets: list[tuple[str, list[list[Any]]]] = []
        for sheet_name in workbook.sheet_names():
            sheet = workbook.sheet_by_name(sheet_name)
            rows = [sheet.row_values(row_idx) for row_idx in range(sheet.nrows)]
            sheets.append((sheet_name, rows))
        return sheets

    @classmethod
    def _format_sheet_rows(cls, rows: Iterable[list[Any]]) -> str:
        cleaned_rows: list[list[str]] = []
        for row in rows:
            str_cells = [cls._format_cell(cell) for cell in row]
            if any(str_cells):
                cleaned_rows.append(str_cells)

        if not cleaned_rows:
            return ""

        headers = cleaned_rows[0]
        use_headers = len(cleaned_rows) > 1 and any(headers)

        if not use_headers:
            return "\n".join(" | ".join(cell for cell in row if cell) for row in cleaned_rows)

        lines: list[str] = []
        for row in cleaned_rows[1:]:
            pairs: list[str] = []
            for idx, val in enumerate(row):
                if not val:
                    continue
                header = headers[idx] if idx < len(headers) and headers[idx] else f"col_{idx + 1}"
                pairs.append(f"{header}: {val}")
            if pairs:
                lines.append(" | ".join(pairs))

        return "\n".join(lines) if lines else " | ".join(cell for cell in headers if cell)

    @staticmethod
    def _format_cell(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value).strip()


class DocumentLoaderFactory:
    """Registry and factory resolving uploaded filenames/MIME types to document loaders."""

    _MIME_EXTENSION_MAP: ClassVar[dict[str, str]] = {
        "text/plain": ".txt",
        "application/pdf": ".pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
        "application/vnd.ms-excel": ".xls",
    }

    def __init__(self) -> None:
        self._loaders: dict[str, BaseDocumentLoader] = {}
        for loader in (TextLoader(), PdfLoader(), DocxLoader(), ExcelLoader()):
            for ext in loader.supported_extensions:
                self.register(ext, loader)

    def register(self, extension: str, loader: BaseDocumentLoader) -> None:
        """Register a loader instance for a lowercase file extension."""
        normalized = extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        self._loaders[normalized] = loader

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """Return sorted tuple of supported extensions."""
        return tuple(sorted(self._loaders))

    def _resolve_extension(self, filename: str, mime_type: str | None = None) -> str:
        ext = Path(filename).suffix.lower()
        if ext in self._loaders:
            return ext
        if mime_type:
            mapped = self._MIME_EXTENSION_MAP.get(mime_type.split(";")[0].strip().lower())
            if mapped and mapped in self._loaders:
                return mapped
        raise UnsupportedFileTypeError(
            f"Unsupported file type for '{filename}'. "
            f"Supported formats: {', '.join(self.supported_extensions)}."
        )

    def supports(self, filename: str, mime_type: str | None = None) -> bool:
        """Return True if the filename or MIME type has a registered loader."""
        try:
            self._resolve_extension(filename, mime_type=mime_type)
            return True
        except UnsupportedFileTypeError:
            return False

    def get_loader(self, filename: str, mime_type: str | None = None) -> BaseDocumentLoader:
        """Return the loader instance matching the file extension or MIME type."""
        ext = self._resolve_extension(filename, mime_type=mime_type)
        return self._loaders[ext]

    def load(
        self,
        data: bytes,
        filename: str,
        mime_type: str | None = None,
    ) -> tuple[str, list[LoadedSection]]:
        """Parse raw bytes using the matching loader and return (source_type, sections)."""
        loader = self.get_loader(filename, mime_type=mime_type)
        sections = loader.load(data, filename)
        return loader.source_type, sections
