"""
Document Processor - handles PDF, DOCX, TXT file extraction
"""
import io
import PyPDF2
import docx
import pandas as pd


def extract_text_from_pdf(file) -> str:
    """Extract text from a PDF file object."""
    text = []
    try:
        reader = PyPDF2.PdfReader(file)
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text.append(f"[Page {page_num + 1}]\n{page_text}")
    except Exception as e:
        raise ValueError(f"Error reading PDF: {str(e)}")
    return "\n\n".join(text)


def extract_text_from_docx(file) -> str:
    """Extract text from a DOCX file object."""
    text = []
    try:
        doc = docx.Document(file)
        for para in doc.paragraphs:
            if para.text.strip():
                text.append(para.text)
        # Also extract tables
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    text.append(row_text)
    except Exception as e:
        raise ValueError(f"Error reading DOCX: {str(e)}")
    return "\n".join(text)


def extract_text_from_txt(file) -> str:
    """Extract text from a TXT file object."""
    try:
        content = file.read()
        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="replace")
        return content
    except Exception as e:
        raise ValueError(f"Error reading TXT: {str(e)}")


def extract_text_from_csv(file) -> str:
    """Extract text from a CSV file object."""
    try:
        df = pd.read_csv(file)
        return df.to_string(index=False)
    except Exception as e:
        raise ValueError(f"Error reading CSV: {str(e)}")


def process_document(uploaded_file) -> str:
    """
    Main entry point: detect file type and extract text.
    Returns the extracted text string.
    """
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)
    elif name.endswith(".docx") or name.endswith(".doc"):
        return extract_text_from_docx(uploaded_file)
    elif name.endswith(".txt"):
        return extract_text_from_txt(uploaded_file)
    elif name.endswith(".csv"):
        return extract_text_from_csv(uploaded_file)
    else:
        raise ValueError(f"Unsupported file type: {uploaded_file.name}")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping chunks for better retrieval.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks
