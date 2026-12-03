import os
from uuid import uuid4

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Document
)


load_dotenv()

COLLECTION_NAME = "ai_notes"

MODEL_NAME = "sentence-transformers/all-minilm-l6-v2"

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

if not QDRANT_URL or not QDRANT_API_KEY:
    raise ValueError("Qdrant credentials are missing in .env file")


client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    cloud_inference=True
)


def create_vector_store(chunks, source_file):

    if not chunks:
        raise ValueError("No chunks available to store")

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=384,
                distance=Distance.COSINE
            )
        )

    points = []

    for chunk in chunks:
        points.append(
            PointStruct(
                id=str(uuid4()),
                vector=Document(
                    text=chunk["text"],
                    model=MODEL_NAME
                ),
                payload={
                    "text": chunk["text"],
                    "page": chunk["page"],
                    "source_file": source_file
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    return client


def search_similar_chunks(question, index, chunks=None, top_k=4):

    results = index.query_points(
        collection_name=COLLECTION_NAME,
        query=Document(
            text=question,
            model=MODEL_NAME
        ),
        limit=top_k
    )

    return [
        point.payload
        for point in results.points
    ]