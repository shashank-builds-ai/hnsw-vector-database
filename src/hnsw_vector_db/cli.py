"""Command-line demo and benchmark.

    hnsw-demo            # small end-to-end walkthrough
    hnsw-demo benchmark  # recall/latency table vs brute force
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from .benchmark import TABLE_HEADER, clustered_vectors, run_benchmark
from .database import VectorDatabase

TOPICS = ["agents", "rag", "gateway", "evals", "drift"]


def demo() -> None:
    dim = 32
    db = VectorDatabase(dim=dim, metric="cosine", m=16, ef_construction=100)
    vectors = clustered_vectors(500, dim, clusters=len(TOPICS), seed=11)
    for i, vector in enumerate(vectors):
        db.insert(f"doc-{i}", vector, {"topic": TOPICS[i % len(TOPICS)], "year": 2024 + i % 3})
    print(f"Inserted {len(db)} synthetic vectors (dim={dim})")
    print(f"Graph: max_level={db.stats()['max_level']} "
          f"nodes_per_layer={db.stats()['nodes_per_layer']} "
          f"edges={db.stats()['directed_edges']}")

    query = vectors[0]
    print("\nTop 5 neighbours of doc-0:")
    for result in db.search(query, k=5):
        print(f"  {result.id:8s} dist={result.distance:.4f}  {result.metadata}")

    print("\nTop 3 with filter topic=rag, year>=2025:")
    for result in db.search(query, k=3, filter={"topic": "rag", "year": {"$gte": 2025}}):
        print(f"  {result.id:8s} dist={result.distance:.4f}  {result.metadata}")

    db.delete("doc-0")
    db.update("doc-1", metadata={"topic": "agents", "year": 2026})
    print(f"\nAfter delete(doc-0) + metadata update(doc-1): size={len(db)}")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "db.json"
        db.save(path)
        restored = VectorDatabase.load(path)
        same = [r.id for r in restored.search(query, k=5)] == \
               [r.id for r in db.search(query, k=5)]
        print(f"Save/load round-trip preserves search results: {same}")


def benchmark() -> None:
    print("Seeded synthetic clustered vectors; recall measured against exact search.\n")
    print(TABLE_HEADER)
    for n, ef_search in [(1_000, 50), (5_000, 50), (5_000, 100), (10_000, 50)]:
        result = run_benchmark(n=n, dim=64, queries=100, k=10, ef_construction=100, ef_search=ef_search)
        print(result.as_row(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(prog="hnsw-demo")
    parser.add_argument("command", nargs="?", default="demo",
                        choices=["demo", "benchmark"])
    args = parser.parse_args()
    benchmark() if args.command == "benchmark" else demo()


if __name__ == "__main__":
    main()
