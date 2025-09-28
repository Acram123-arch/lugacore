from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from qdrant_client.http.models import PayloadSchemaType, Filter, FieldCondition, MatchValue
import uuid
from typing import Optional


class Retriever:
    def __init__(self, *args):
        """

        :param args: fields to be used as payload for filtering queries
        """
        self.client = QdrantClient(":memory:")
        self.collection_name = 'test_collection'
        self.filters = args
        self._init_collection()

    def _init_collection(self):
        existing_collections = [col.name for col in self.client.get_collections().collections]
        if self.collection_name not in existing_collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE)
            )
        for field in self.filters:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD
            )

    def upsert_vectors(self, vectors: list[list[float]], chunks: list[dict], batch_size: Optional[int] = None,
                       **kwargs):
        """
        upsert_vectors uploads vectors to the qdrant collection and takes these parameters
        :param chunks:
        :param vectors: list[list[float]]
        :param batch_size:int | None
        :param kwargs: keyword arguments for payload incase they were defined
        :return:
        """
        points = [PointStruct(
            id=uuid.uuid4().hex,
            vector=vectors[i],
            payload={"text": chunks[i]['chunk'],**kwargs}
            # put payloads if they exist
        ) for i in range(len(chunks))]

        if batch_size:
            start_index = 0
            while start_index < len(vectors):
                end_index = start_index + batch_size
                self.client.upsert(
                    collection_name=self.collection_name,
                    wait=True,
                    points=points[start_index:end_index],
                )

                start_index += batch_size
        else:
            self.client.upsert(
                collection_name=self.collection_name,
                wait=True,
                points=points
            )

    def search(self, query_vector: list[float], limit: Optional[int] = None, **kwargs):

        """
        :param query_vector:
        :param limit:
        :param kwargs:
        :return:
        """
        must_conditions = []
        for key, value in kwargs.items():
            must_conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
        query_filter = Filter(must=must_conditions) if must_conditions else None
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            with_payload=True,
            limit=limit
        ).points
        return result
