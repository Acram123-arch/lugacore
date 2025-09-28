from typing import Optional

from google import genai
from dotenv import load_dotenv
from google.genai import types

import os


"""load_dotenv()
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')"""


class GeminiEmbedder:

    def __init__(self, embedding_model: str,
                 #chunks: list[dict],
                 gemini_api_key: str,
                 #task_type:str=None,
                 vector_size: int = 768):
        """
        :param embedding_model: str gemini embedding model
        :param chunks: list[dict] -- chunks to be vectorised by the model
        :param task_type:
        :param vector_size:
        :param gemini_api_key:
        """
        self.model = embedding_model
        #self.chunks = chunks
        self.vector_size = vector_size
        #self.task_type = task_type,
        self.gemini_api_key = gemini_api_key
        self.client = genai.Client(api_key=self.gemini_api_key)

    def get_embeddings(self,chunks:list[dict],task_type:Optional[str]=None) -> list[list[float]]:
        """

        :return: return list of vector lists
        """
        embeddings = []
        for index, chunk in enumerate(chunks):
            result = self.client.models.embed_content(
                model=self.model,
                contents=chunk['chunk'],
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.vector_size)
            )
            embedding = result.embeddings[0].values
            if len(embedding) != self.vector_size:
                raise ValueError(f"Embedding size mismatch for chunk {index}. "
                                 f"Expected {self.vector_size}, got {len(embedding)}")
            embeddings.append(embedding)

        return embeddings
    def get_query_vector(self,question,task_type:Optional[str]=None)->list[float]:
        result = self.client.models.embed_content(
            model=self.model,
            contents=question,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.vector_size)
        )
        embedding = result.embeddings[0].values
        return embedding


