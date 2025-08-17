from pymilvus import MilvusClient
from dotenv import load_dotenv
import os
from pymilvus import model

# Load environment variables from .env if present
load_dotenv()

# Access environment variables
milvus_url = os.getenv("MILVUS_URL", "http://localhost:19530")
default_collection = "demo_collection"

# For Milvus Standalone/Server (default host and port)
client = MilvusClient(
    uri=milvus_url  # Change host/port if needed
)

print("Connected to Milvus Server")
print("List of Collections: before creation : ", client.list_collections())

# Check if collection exists and create if not
if client.has_collection(collection_name=default_collection):
    print("Collection already exists")
    # client.drop_collection(collection_name=default_collection)
else:
    print("Collection does not exist. Creating a new collection...")
    client.create_collection(collection_name=default_collection, dimension=768, metric_type="L2")

print("List of Collections: after creation : ", client.list_collections())

# This will download a small embedding model "paraphrase-albert-small-v2" (~50MB).
embedding_fn = model.DefaultEmbeddingFunction()

# Text strings to search from.
docs = [
    "Artificial intelligence was founded as an academic discipline in 1956.",
    "Alan Turing was the first person to conduct substantial research in AI.",
    "Born in Maida Vale, London, Turing was raised in southern England.",
]
# Query vector(s) generated from the search question(s).
query_vectors = embedding_fn.encode_queries(["wht is artificial intelligence?"])

vectors = embedding_fn.encode_documents(docs)
# The output vector has 768 dimensions, matching the collection that we just created.
print("Dim:", embedding_fn.dim, vectors[0].shape)  # Dim: 768 (768,)

# Each entity has id, vector representation, raw text, and a subject label that we use
# to demo metadata filtering later.
data = [
    {"id": i, "vector": vectors[i], "text": docs[i], "subject": "history"}
    for i in range(len(vectors))
]

print("Data has", len(data), "entities, each with fields: ", data[0].keys())
print("Vector dim:", len(data[0]["vector"]))

# Insert Data
res = client.insert(collection_name="demo_collection", data=data)

print(res)

# Vector search
# Milvus accepts one or multiple vector search requests at the same time. The value of the query_vectors variable is a list of vectors,
# where each vector is an array of float numbers.

res = client.search(
    collection_name=default_collection,  # target collection
    data=query_vectors,  # query vectors
    limit=2,  # number of returned entities
    output_fields=["text", "subject"],  # specifies fields to be returned
)

print(res)

# Delete Collection
print("Deleting vector ids...")
res = client.delete(collection_name=default_collection, ids=[0, 2])

print(res)

# Delete Collection
print("Deleting collection...")
res = client.drop_collection(collection_name=default_collection)

print(res)


