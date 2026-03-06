import fitz  # pymupdf
import pdfplumber
import pytesseract
from pathlib import Path
from PIL import Image
import os
from dotenv import load_dotenv

load_dotenv()

CACHE_DIR = Path(os.getenv("CACHE_DIR", "data/cache"))


def extract_text_pages(pdf_path: str, doc_name: str = None) -> list:
    """Extract text from each page. Falls back to OCR for scanned pages."""
    doc_name = doc_name or Path(pdf_path).name
    pages = []
    doc = fitz.open(pdf_path)
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if not text:
            text = _ocr_page(page, doc_name, i + 1)
        if text:
            pages.append({
                "page_num": i + 1,
                "text": text,
                "chunk_type": "text",
                "doc_name": doc_name,
                "section": None,
            })
    doc.close()
    return pages


def _ocr_page(page, doc_name: str, page_num: int) -> str:
    """Render page to image and run pytesseract OCR."""
    try:
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        text = pytesseract.image_to_string(img, lang="ind+eng")
        return text.strip()
    except Exception as e:
        print(f"[WARNING] OCR failed for {doc_name} p.{page_num}: {e}")
        return ""


def _table_to_markdown(table: list) -> str:
    """Convert pdfplumber table (list of lists) to Markdown."""
    if not table:
        return ""
    rows = []
    for i, row in enumerate(table):
        cells = [str(cell or "").replace("\n", " ").strip() for cell in row]
        rows.append("| " + " | ".join(cells) + " |")
        if i == 0:
            rows.append("| " + " | ".join(["---"] * len(cells)) + " |")
    return "\n".join(rows)


def extract_tables(pdf_path: str, doc_name: str = None) -> list:
    """Extract tables using pdfplumber, return as Markdown chunks."""
    doc_name = doc_name or Path(pdf_path).name
    tables = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            for table in page.extract_tables():
                if not table:
                    continue
                md = _table_to_markdown(table)
                if md:
                    tables.append({
                        "page_num": i + 1,
                        "text": md,
                        "chunk_type": "table",
                        "doc_name": doc_name,
                        "section": None,
                    })
    return tables


def parse_pdf(pdf_path: str, doc_name: str = None) -> list:
    """Full PDF parse: text pages + tables. Returns combined chunk list."""
    doc_name = doc_name or Path(pdf_path).name
    chunks = []
    chunks.extend(extract_text_pages(pdf_path, doc_name))
    chunks.extend(extract_tables(pdf_path, doc_name))
    return chunks
