import re
from typing import List
from docx import Document


def extract_text_from_document(file)->str:
    """EXTRACT ALL TEXT FROM UPLOADED FILE"""
    doc = Document(file)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)

def chunk_text(text:str, max_tokens:int = 250)-> List[str]:
    """Chunk text roughly by tokens"""
    # split by sentences  for better chunking
    sentences = re.split(r"(?<=[.!?])+",text)
    chunks= []
    current_chunk = ""
    current_tokens = 0
    for sentence in sentences:
        approx_tokens = len(sentence)//4
        if current_tokens + approx_tokens > max_tokens and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + " "
            current_token  = approx_tokens
        else:
            current_chunk +=  sentence + " "
            current_tokens += approx_tokens
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

