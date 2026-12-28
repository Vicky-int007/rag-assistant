import os
import re
import hashlib
from pathlib import Path
import json
from typing import List, Dict, Any, Tuple
from pypdf import PdfReader
from docx import Document
from logger import logger, RequestTimer

class DocumentParser:
    """
    Handles text extraction from multiple file formats: TXT, PDF, DOCX.
    """
    @staticmethod
    def parse_txt(file_path: Path) -> List[Dict[str, Any]]:
        """Parses raw text files."""
        logger.info(f"Parsing TXT file: {file_path.name}")
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        
        # TXT files have only one page (page 1)
        return [{"text": text, "page_number": 1, "section": "Main"}]

    @staticmethod
    def parse_pdf(file_path: Path) -> List[Dict[str, Any]]:
        """Parses PDF files and tracks page numbers and sections."""
        logger.info(f"Parsing PDF file: {file_path.name}")
        reader = PdfReader(file_path)
        pages_content = []
        current_section = "Introduction"
        
        # Simple regex to find headers in text
        header_pattern = re.compile(r'^(?:[0-9]+\.|\b[A-Z][A-Z\s]{3,}\b)', re.MULTILINE)
        
        for idx, page in enumerate(reader.pages):
            page_num = idx + 1
            text = page.extract_text() or ""
            
            # Simple section detection: look at the first few lines of the page
            lines = [line.strip() for line in text.split("\n") if line.strip()]
            if lines:
                first_line = lines[0]
                if header_pattern.match(first_line) and len(first_line) < 100:
                    current_section = first_line
            
            pages_content.append({
                "text": text,
                "page_number": page_num,
                "section": current_section
            })
            
        return pages_content

    @staticmethod
    def parse_docx(file_path: Path) -> List[Dict[str, Any]]:
        """Parses DOCX files."""
        logger.info(f"Parsing DOCX file: {file_path.name}")
        doc = Document(file_path)
        full_text = []
        current_section = "Main"
        pages_content = []
        
        # Since DOCX doesn't have reliable page numbers locally without rendering,
        # we treat sections/headings as page dividers or accumulate paragraphs.
        current_page_text = []
        paragraph_count = 0
        
        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
                
            # Detect section from heading styles or bold text
            if paragraph.style.name.startswith("Heading"):
                # If we have accumulated text, save it as a "page"
                if current_page_text:
                    pages_content.append({
                        "text": "\n".join(current_page_text),
                        "page_number": len(pages_content) + 1,
                        "section": current_section
                    })
                    current_page_text = []
                current_section = text
                
            current_page_text.append(text)
            paragraph_count += 1
            
            # Subdivide DOCX into virtual pages of roughly 10 paragraphs to maintain page structure
            if paragraph_count % 12 == 0:
                pages_content.append({
                    "text": "\n".join(current_page_text),
                    "page_number": len(pages_content) + 1,
                    "section": current_section
                })
                current_page_text = []

        if current_page_text:
            pages_content.append({
                "text": "\n".join(current_page_text),
                "page_number": len(pages_content) + 1,
                "section": current_section
            })
            
        return pages_content

    @classmethod
    def extract_content(cls, file_path: Path) -> List[Dict[str, Any]]:
        ext = file_path.suffix.lower()
        if ext == ".txt":
            return cls.parse_txt(file_path)
        elif ext == ".pdf":
            return cls.parse_pdf(file_path)
        elif ext in [".docx", ".doc"]:
            return cls.parse_docx(file_path)
        else:
            logger.warning(f"Unsupported file format: {ext} for file {file_path.name}")
            return []

class SemanticChunker:
    """
    Splits document text into semantic chunks of target tokens/words with overlap.
    """
    def __init__(self, target_chunk_size: int = 600, overlap: int = 100):
        # 1 token is roughly 0.75 words.
        # Target tokens: 500-800.
        # We'll use word-count based chunking:
        # 500 tokens -> ~375 words
        # 800 tokens -> ~600 words
        # Target chunk size: 600 tokens -> ~450 words
        # Overlap: 100 tokens -> ~75 words
        self.target_words = int(target_chunk_size * 0.75)
        self.overlap_words = int(overlap * 0.75)

    def split_text_into_sentences(self, text: str) -> List[str]:
        """Splits a block of text into sentences using regex."""
        # Split on sentence boundaries but keep abbreviations intact
        sentence_end = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s')
        sentences = sentence_end.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def create_chunks(self, pages_content: List[Dict[str, Any]], source_doc: str) -> List[Dict[str, Any]]:
        """
        Processes pages of a document and splits them into semantic chunks.
        Tracks source, page numbers, and section headings.
        """
        chunks = []
        
        for item in pages_content:
            text = item["text"]
            page_num = item["page_number"]
            section = item["section"]
            
            sentences = self.split_text_into_sentences(text)
            if not sentences:
                continue
                
            current_chunk_words: List[str] = []
            current_word_count = 0
            
            # Track sentences in the current chunk to calculate overlap
            current_chunk_sentences: List[str] = []
            
            for sentence in sentences:
                sentence_words = sentence.split()
                sentence_word_count = len(sentence_words)
                
                # If adding this sentence exceeds the target chunk size, save the current chunk
                if current_word_count + sentence_word_count > self.target_words and current_chunk_words:
                    chunk_text = " ".join(current_chunk_sentences)
                    chunks.append({
                        "text": chunk_text,
                        "metadata": {
                            "source_doc": source_doc,
                            "page_number": page_num,
                            "section": section,
                            "token_count_est": int(len(chunk_text.split()) / 0.75)
                        }
                    })
                    
                    # Compute overlap (keep trailing sentences/words)
                    # We backtrack sentences until we hit overlap_words
                    overlap_sentences = []
                    overlap_count = 0
                    for s in reversed(current_chunk_sentences):
                        s_words = len(s.split())
                        if overlap_count + s_words <= self.overlap_words:
                            overlap_sentences.insert(0, s)
                            overlap_count += s_words
                        else:
                            break
                            
                    current_chunk_sentences = overlap_sentences
                    current_chunk_words = [w for s in current_chunk_sentences for w in s.split()]
                    current_word_count = sum(len(s.split()) for s in current_chunk_sentences)
                
                current_chunk_sentences.append(sentence)
                current_chunk_words.extend(sentence_words)
                current_word_count += sentence_word_count
                
            # Add any remaining text
            if current_chunk_sentences:
                chunk_text = " ".join(current_chunk_sentences)
                chunks.append({
                    "text": chunk_text,
                    "metadata": {
                        "source_doc": source_doc,
                        "page_number": page_num,
                        "section": section,
                        "token_count_est": int(len(chunk_text.split()) / 0.75)
                    }
                })
                
        return chunks

def calculate_file_hash(file_path: Path) -> str:
    """Calculates MD5 hash of a file to check for changes."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        buf = f.read(65536)
        while len(buf) > 0:
            hasher.update(buf)
            buf = f.read(65536)
    return hasher.hexdigest()
