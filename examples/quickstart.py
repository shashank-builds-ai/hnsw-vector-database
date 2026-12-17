"""Minimal end-to-end example: insert, filtered search, persist, reload."""

from hnsw_vector_db import VectorDatabase, clustered_vectors

db = VectorDatabase(dim=32, metric="cosine", m=16, ef_construction=100, ef_search=50)
for i, vector in enumerate(clustered_vectors(1000, 32, clusters=10, seed=1)):
    db.insert(f"doc-{i}", vector, {"topic": ["ai", "data"][i % 2], "year": 2024 + i % 3})

query = db.get("doc-0")[0]
for result in db.search(query, k=3, filter={"topic": "ai", "year": {"$gte": 2025}}):
    print(result.id, round(result.distance, 4), result.metadata)

db.save("vectors.json")
restored = VectorDatabase.load("vectors.json")
print("reloaded size:", len(restored))
