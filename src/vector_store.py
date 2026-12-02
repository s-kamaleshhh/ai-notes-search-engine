

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)
from sentence_transformers import SentenceTransformer
from uuid import uuid4


model = SentenceTransformer("all-MiniLM-L6-v2")

COLLECTION_NAME = "ai_notes"

client = QdrantClient(path="qdrant_storage")


def create_vector_store(chunks, source_file):

    if not chunks:
        raise ValueError("No chunks available to store")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=len(embeddings[0]),
                distance=Distance.COSINE
            )
        )

    points = []

    for chunk, embedding in zip(chunks, embeddings):
        points.append(
            PointStruct(
                id=str(uuid4()),
                vector=embedding.tolist(),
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

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    results = index.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding[0].tolist(),
        limit=top_k
    )

    return [
        point.payload
        for point in results.points
    ]
