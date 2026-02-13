"""
Document processing module for handling various file types
"""

import os
import re
from typing import List, Dict, Optional
import pdfplumber
from docx import Document
import config


class DocumentProcessor:
    """Processes documents and extracts text content with scientific awareness"""

    def __init__(self):
        self.supported_extensions = config.SUPPORTED_EXTENSIONS
        self.section_patterns = [
            r"^(?:[0-9]+\.)?\s*(Abstract|Introduction|Methods|Methodology|Results|Discussion|Conclusion|References|Related Work|Experiment|Background|Impact Statement|Ethics Statement|Broader Impact|Acknowledgments|Author Contributions|Appendix)\b",
            r"^#{1,3}\s+(.+)$",
        ]

    def extract_text_with_metadata(self, file_path: str) -> List[Dict]:
        """Extract text and page-level metadata from a document"""
        file_ext = os.path.splitext(file_path)[1].lower()

        if file_ext == ".pdf":
            return self._extract_from_pdf_with_metadata(file_path)
        elif file_ext in [".txt", ".md"]:
            text = self._extract_from_txt(file_path)
            return [{"text": text, "metadata": {"page": 1}}]
        elif file_ext == ".docx":
            text = self._extract_from_docx(file_path)
            return [{"text": text, "metadata": {"page": 1}}]
        else:
            raise ValueError(f"Unsupported file type: {file_ext}")

    def extract_text(self, file_path: str) -> str:
        """Legacy support for simple extraction"""
        pages = self.extract_text_with_metadata(file_path)
        return "\n\n".join([p["text"] for p in pages])

    def _extract_from_pdf_with_metadata(self, file_path: str) -> List[Dict]:
        """Extract text and tables from PDF file with layout preservation"""
        pages_content = []
        try:
            with pdfplumber.open(file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    # 1. Extract plain text
                    text = page.extract_text() or ""

                    # 2. Extract tables and convert to Markdown
                    tables = page.extract_tables()
                    if tables:
                        table_texts = []
                        for table in tables:
                            md_table = self._format_table_as_markdown(table)
                            if md_table:
                                table_texts.append(md_table)

                        if table_texts:
                            text += (
                                "\n\n### Tables extracted from this page:\n"
                                + "\n\n".join(table_texts)
                            )

                    text = re.sub(r" +", " ", text).strip()
                    pages_content.append({"text": text, "metadata": {"page": i + 1}})
        except Exception as e:
            raise Exception(f"Error reading PDF with pdfplumber: {str(e)}")
        return pages_content

    def _format_table_as_markdown(self, table: List[List[Optional[str]]]) -> str:
        """Convert a list-based table to a Markdown string"""
        if not table or not any(table):
            return ""
        processed_table = []
        for row in table:
            processed_row = [
                str(cell).replace("\n", " ").strip() if cell is not None else ""
                for cell in row
            ]
            processed_table.append(processed_row)

        if not processed_table:
            return ""

        headers = processed_table[0]
        rows = processed_table[1:]

        md = "| " + " | ".join(headers) + " |\n"
        md += "| " + " | ".join(["---"] * len(headers)) + " |\n"

        for row in rows:
            md += "| " + " | ".join(row) + " |\n"

        return md

    def _extract_from_txt(self, file_path: str) -> str:
        """Extract text from text file"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            raise Exception(f"Error reading text file: {str(e)}")

    def _extract_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        text = ""
        try:
            doc = Document(file_path)
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
        except Exception as e:
            raise Exception(f"Error reading DOCX: {str(e)}")
        return text

    def chunk_scientific_text(
        self, pages: List[Dict], chunk_size: int = None, chunk_overlap: int = None
    ) -> List[Dict]:
        """
        Split text into chunks while preserving section boundaries and identifying headers.
        Returns list of dicts with 'text' and 'metadata'.
        """
        chunk_size = chunk_size or config.CHUNK_SIZE
        chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP

        all_chunks = []
        current_section = "Main"

        for page in pages:
            text = page["text"]
            page_num = page["metadata"]["page"]

            lines = text.split("\n")
            p_text = ""

            for line in lines:
                is_header = False
                for pattern in self.section_patterns:
                    match = re.search(pattern, line, re.IGNORECASE)
                    if match:
                        if p_text.strip():
                            chunks = self._chunk_segment(
                                p_text,
                                current_section,
                                page_num,
                                chunk_size,
                                chunk_overlap,
                            )
                            all_chunks.extend(chunks)
                            p_text = ""

                        current_section = (
                            match.group(1) if match.groups() else line.strip()
                        )
                        is_header = True
                        break

                if not is_header:
                    p_text += line + "\n"

            if p_text.strip():
                chunks = self._chunk_segment(
                    p_text, current_section, page_num, chunk_size, chunk_overlap
                )
                all_chunks.extend(chunks)

        return all_chunks

    def _chunk_segment(
        self, text: str, section: str, page: int, chunk_size: int, chunk_overlap: int
    ) -> List[Dict]:
        """Helper to chunk a segment of text with metadata"""
        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            if end < len(text):
                lookback = int(chunk_size * 0.2)
                segment = text[start:end]

                last_newline = segment.rfind("\n")
                last_period = segment.rfind(". ")

                break_point = max(last_newline, last_period)

                if break_point != -1 and break_point > (chunk_size - lookback):
                    end = start + break_point + 1

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {"text": chunk_text, "metadata": {"section": section, "page": page}}
                )

            start = end - chunk_overlap
            if start < 0:
                start = 0
            if end >= len(text):
                break

        return chunks

    def chunk_text(
        self, text: str, chunk_size: int = None, chunk_overlap: int = None
    ) -> List[str]:
        """Legacy support for simple chunking - returns List[str]"""
        pages = [{"text": text, "metadata": {"page": 1}}]
        chunks = self.chunk_scientific_text(pages, chunk_size, chunk_overlap)
        return [c["text"] for c in chunks]
