import os
import math
import requests
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)
from uuid import uuid4


load_dotenv()

COLLECTION_NAME = "ai_notes"

MODEL_URL = (
    "https://router.huggingface.co/hf-inference/models/"
    "sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"
)

HF_TOKEN = os.getenv("HF_TOKEN")

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

if not HF_TOKEN:
    raise ValueError("HF_TOKEN is missing in .env file")

if not QDRANT_URL or not QDRANT_API_KEY:
    raise ValueError("Qdrant credentials are missing in .env file")

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)


def get_embedding(text):

    response = requests.post(
        MODEL_URL,
        headers={
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json"
        },
        json={
            "inputs": text,
            "options": {
                "wait_for_model": True
            }
        },
        timeout=120
    )

    if not response.ok:
        raise RuntimeError(
            f"Hugging Face API error: "
            f"{response.status_code} - {response.text}"
        )

    output = response.json()

    if isinstance(output, dict):
        raise RuntimeError(f"Unexpected Hugging Face response: {output}")

    # Handle an optional batch wrapper
    if (
        len(output) == 1
        and isinstance(output[0], list)
        and output[0]
        and isinstance(output[0][0], list)
    ):
        output = output[0]

    # Convert token embeddings into one sentence embedding
    if output and isinstance(output[0], list):
        embedding = [
            sum(token[index] for token in output) / len(output)
            for index in range(len(output[0]))
        ]
    else:
        embedding = output

    # Normalize the embedding
    magnitude = math.sqrt(sum(value * value for value in embedding))

    if magnitude == 0:
        raise ValueError("Generated embedding has zero magnitude")

    return [value / magnitude for value in embedding]


def create_vector_store(chunks, source_file):

    if not chunks:
        raise ValueError("No chunks available to store")

    embeddings = [
        get_embedding(chunk["text"])
        for chunk in chunks
    ]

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
                vector=embedding,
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

    query_embedding = get_embedding(question)

    results = index.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k
    )

    return [
        point.payload
        for point in results.points
    ]


