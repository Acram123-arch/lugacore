"""from qdrant_client import QdrantClient
from qdrant_client.http import models as rest
from typing import List, Optional
from qdrant_client.http.models import PointStruct
from qdrant_client.http.models import Filter,FieldCondition,MatchValue
import uuid
from dotenv import load_dotenv
import os

load_dotenv()
COLLECTION_NAME="cbc_notes"


class QdrantService:
    def __init__(self):
        self.client = QdrantClient(
            url=os.getenv('QDRANT_URL'),
            api_key=os.getenv('QDRANT_API_KEY'),
            prefer_grpc=False,
            timeout=120
        )
        self._init_collection()
    def _init_collection(self):
        existing = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_NAME not in existing:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=rest.VectorParams(
                    size=768,
                    distance=rest.Distance.COSINE
                ),
                optimizers_config=rest.OptimizersConfigDiff(memmap_threshold=20000),
                on_disk_payload=True
            )
            for field in ['topic','subject','class']:
                try:
                    self.client.create_payload_index(
                        collection_name=COLLECTION_NAME,
                        field_name=field,
                        field_schema=rest.PayloadSchemaType.KEYWORD
                    )
                except Exception:
                    pass
    def upsert_vectors(self, vectors:List[List[float]],chunks:List[str],topic:str,subject:str,class_name:str):
        points = [PointStruct(
            id=str(uuid.uuid4()),
            vector=vectors[i],
            payload={
                "text":chunks[i],
                "topic":topic,
                "subject":subject,
                "class":class_name
            }
        ) for i in range(len(chunks))]
        BATCH_SIZE=64
        for i in range(0, len(points),BATCH_SIZE):
            self.client.upsert(collection_name=COLLECTION_NAME,points=points[i:i+BATCH_SIZE])
    def search(self,query_vector:List[float],topic:Optional[str]=None, subject:Optional[str]=None,
               class_name:Optional[str]=None,limit:int=5):
        must_conditions=[]
        if topic:

            must_conditions.append(FieldCondition(key="topic",match=MatchValue(value=topic)))
        if subject:
            must_conditions.append(FieldCondition(key="subject",match=MatchValue(value=subject)))
        if class_name:
            must_conditions.append(FieldCondition(key="class",match=MatchValue(value=class_name)))
        query_filter = Filter(must=must_conditions) if must_conditions else None
        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query = query_vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=True
        ).points
        return results"""