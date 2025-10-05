from typing import Optional
from google import genai
from google.genai import types
from ragify.logger import logger

class GeminiEmbedder:

    def __init__(self, embedding_model: str,
                 gemini_api_key: str,
                 vector_size: int = 768):
        """
        Initializing RAG embedder
        :param embedding_model: (str) name or identifier of gemini embedding model
        :param vector_size: (int) vector dimensionality of the generated embeddings. Defaults to 768
        :param gemini_api_key:(str) API key to be used to authenticate user with the embedding provider
        """

        self.model = embedding_model
        self.vector_size = vector_size
        self.gemini_api_key = gemini_api_key
        try:
            self.client = genai.Client(api_key=self.gemini_api_key)
        except Exception as error:
            logger.error(f'{str(error)}',exc_info=True)

    def get_embeddings(self, chunks: list[dict], batch_size: int = None, task_type: Optional[str] = None) -> list[
        list[float]]:

        """
        :param chunks:
        :param batch_size:
        :param task_type:
        :return:
        """


        batch = [[split.get('chunk') for split in chunks[i:i + batch_size]] for i in range(0, len(chunks), batch_size)]
        embeddings = []
        for index, chunk in enumerate(batch):
            try:
                result = self.client.models.embed_content(
                    model=self.model,
                    contents=chunk,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.vector_size)
                )
                embedding = result.embeddings[0].values
                if len(embedding) != self.vector_size:
                    logger.error(f"Embedding size mismatch for batch {index}. "
                                     f"Expected {self.vector_size}, got {len(embedding)}")
                embeddings.append(embedding)
            except Exception as error:
                logger.error(f'{str(error)} - Embedding failed', exc_info=True)
        logger.info(f'Generated {len(embeddings)} Embedding successful')
        return embeddings

    def get_query_vector(self, question: str | list[str], task_type: Optional[str] = None) -> list[list[float]]:
        embeddings = []
        try:

            result = self.client.models.embed_content(
                model=self.model,
                contents=question,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.vector_size)
            )
            embedding = result.embeddings[0].values
            embeddings.append(embedding)
            logger.info('Embedding successful')

        except Exception as e:
            logger.error(f'{str(e)} - Embedding of {question} failed', exc_info=True)
        return embeddings