import os
import google.generativeai as genai
import asyncio
from typing import List
from google.generativeai import GenerativeModel
from google.generativeai  import types
from . import schemas
from dotenv import load_dotenv


load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-1.5-flash")

async def ask_gemini(prompt:schemas.Prompt):
    context = (
        "You are an expert in Ugandan Physics teacher helping ordinary level competence based  curriculum students."
        "Explain clearly with examples relevant to uganda. give short responses."
    )
    full_prompt  = f"{context}\n Student question:{prompt.question}\n Answer:"
    loop =  asyncio.get_running_loop()
    response = await loop.run_in_executor(None, lambda:model.generate_content(full_prompt))
    return  response.text.strip()

class GeminiService:
    def __init__(self):
        self.model = "gemini-1.5-flash"
        self.embedding_model = "gemini-embedding-001"
        self.expected_vector_size=768
    def embed_chunks(self, chunks:List[str])->List[List[float]] |None:
        embeddings  = []
        for idx, chunk in enumerate(chunks):
            result = genai.embed_content(
                model=self.embedding_model,
                content=chunk,
                output_dimensionality=768
            )
            embedding = result["embedding"]
            if len(embedding) != self.expected_vector_size:
                raise ValueError(f"Embedding size mismatch for chunk {idx}. "
                                 f"Expected {self.expected_vector_size}, got {len(embedding)}")
            embeddings.append(embedding)
        return embeddings

    """return [genai.embed_content(model=self.embedding_model,content=chunk,output_dimensionality=768)["embedding"]for chunk in chunks]"""
    """def _embed_single(self, text:str)->List[float]:
        pass"""
    def generate_answer(self, context:str, question:str)->str:
        prompt =  (f"You are an expert in Ugandan Physics teacher helping competence based curriculum students. "
                   f"Explain clearly with examples relevant in Uganda using the following context   to answer:\n\n {context} \n\nQuestion:{question}")
        response =  genai.GenerativeModel(self.model).generate_content(prompt)
        return response.text.strip()
