"""HNSW vector database, implemented from scratch in pure Python."""

from .benchmark import BenchmarkResult, clustered_vectors, run_benchmark
from .database import SearchResult, VectorDatabase
from .exact import ExactIndex
from .hnsw import HNSWIndex

__all__ = [
    "BenchmarkResult",
    "ExactIndex",
    "HNSWIndex",
    "SearchResult",
    "VectorDatabase",
    "clustered_vectors",
    "run_benchmark",
]

__version__ = "0.1.0"
