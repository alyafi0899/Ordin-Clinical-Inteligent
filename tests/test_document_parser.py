from io import BytesIO
import builtins
import unittest
from unittest.mock import patch

from docx import Document

import document_parser


class DocumentParserTests(unittest.TestCase):
    def test_extracts_utf8_text_and_markdown(self):
        result = document_parser.extract_document_text(
            "note.md",
            b"\xef\xbb\xbfClinical summary: stable.",
        )
        self.assertEqual(result, "Clinical summary: stable.")

    def test_extracts_pdf_text(self):
        class FakePage:
            def __init__(self, text):
                self.text = text

            def extract_text(self):
                return self.text

        class FakeReader:
            is_encrypted = False
            pages = [FakePage("Page one"), FakePage("Page two")]

        with patch("pypdf.PdfReader", return_value=FakeReader()):
            result = document_parser.extract_document_text("report.pdf", b"pdf")

        self.assertEqual(result, "Page one\nPage two")

    def test_scanned_pdf_requires_ocr(self):
        class FakePage:
            def extract_text(self):
                return None

        class FakeReader:
            is_encrypted = False
            pages = [FakePage()]

        with patch("pypdf.PdfReader", return_value=FakeReader()):
            with self.assertRaisesRegex(document_parser.DocumentReadError, "OCR"):
                document_parser.extract_document_text("scan.pdf", b"pdf")

    def test_extracts_docx_paragraphs_and_tables(self):
        document = Document()
        document.add_paragraph("Clinical summary")
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "History"
        table.cell(0, 1).text = "Example"
        buffer = BytesIO()
        document.save(buffer)

        result = document_parser.extract_document_text("note.docx", buffer.getvalue())

        self.assertEqual(result, "Clinical summary\nHistory | Example")

    def test_rejects_unsupported_and_invalid_text_files(self):
        with self.assertRaisesRegex(document_parser.DocumentReadError, "Unsupported"):
            document_parser.extract_document_text("note.doc", b"binary")
        with self.assertRaisesRegex(document_parser.DocumentReadError, "UTF-8"):
            document_parser.extract_document_text("note.txt", b"\xff")

    def test_missing_docx_dependency_is_reported_when_docx_is_used(self):
        original_import = builtins.__import__

        def import_without_docx(name, *args, **kwargs):
            if name == "docx":
                raise ModuleNotFoundError("No module named 'docx'", name="docx")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_without_docx):
            with self.assertRaisesRegex(
                document_parser.DocumentReadError,
                "python-docx.*requirements-ui.txt",
            ):
                document_parser.extract_document_text("note.docx", b"docx")

    def test_truncates_long_document_text(self):
        result = document_parser.extract_document_text(
            "long.txt",
            b"a" * (document_parser.MAX_DOCUMENT_CHARS + 10),
        )
        self.assertTrue(result.endswith("[Document text truncated.]"))
        self.assertEqual(
            len(result),
            document_parser.MAX_DOCUMENT_CHARS
            + len("\n[Document text truncated.]"),
        )


if __name__ == "__main__":
    unittest.main()
