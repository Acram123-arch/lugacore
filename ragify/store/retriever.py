from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, ScoredPoint, PointStruct
from qdrant_client.http.models import PayloadSchemaType, Filter, FieldCondition, MatchValue
import uuid
from typing import Optional
from ragify.logger import logger


class Retriever:
    def __init__(self, *args, url: str, api_key: str, collection_name: str):
        """
        :param args: fields to be used as payload for filtering queries
        :param url: (str)
        :param api_key:
        :param collection_name:
        """
        try:
            self.client = QdrantClient(
                url=url,
                api_key=api_key,
                prefer_grpc=False,
                timeout=120,
            )
        except Exception as error:
            logger.error(f'{str(error)} - Connection failed', exc_info=True)

        self.collection_name = collection_name
        self.filters = args
        self._init_collection()

    def _init_collection(self):
        existing_collections = [col.name for col in self.client.get_collections().collections]
        try:
            if self.collection_name not in existing_collections:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=768, distance=Distance.COSINE)
                )
        except Exception as error:
            logger.error(f'{str(error)} - Creating Collection of name-{self.collection_name} failed', exc_info=True)
        try:
            for field in self.filters:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD
                )
        except Exception as error:
            logger.error(f'{str(error)} - Payloads need to unique', exc_info=True)

    def upsert_vectors(self, vectors: list[list[float]], chunks: list[dict], batch_size: Optional[int] = None,
                       **kwargs) -> None:
        """
        upsert_vectors uploads vectors to the qdrant collection and takes these parameters
        :param chunks:
        :param vectors: list[list[float]]
        :param batch_size:int | None
        :param kwargs: keyword arguments for payload incase they were defined
        :return: None
        """
        batch = [[split.get('chunk') for split in chunks[i:i + batch_size]] for i in range(0, len(chunks), batch_size)]

        points = [PointStruct(
            id=uuid.uuid4().hex,
            vector=vectors[i],
            payload={"text": chunks[i].get('chunk'), **kwargs}
        ) for i in range(len(batch))]
        try:
            self.client.upsert(
                collection_name=self.collection_name,
                wait=True,
                points=points
            )
            logger.info(f'Stored {len(vectors)} embeddings into vector database')
        except Exception as error:
            logger.error(f'{str(error)} - Storing Vectors Failed', exc_info=True)

    def search(self, query_vector: list[list[float]], limit: Optional[int] = 5, **kwargs) -> list[ScoredPoint]:
        """
        :param query_vector:
        :param limit:
        :param kwargs:
        :return:
        """
        scored_points = []
        logger.info('Querying vector database...')
        try:
            must_conditions = []
            for key, value in kwargs.items():
                must_conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
            query_filter = Filter(must=must_conditions) if must_conditions else None
            result = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector[0],
                query_filter=query_filter,
                with_payload=True,
                limit=limit
            ).points
            scored_points.extend(result)
        except Exception as error:
            logger.error(f'{str(error)} - Querying database Failed', exc_info=True)
        return scored_points
