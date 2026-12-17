"""Exact brute-force baseline: scans every vector, always correct.

This is the ground truth the HNSW index is measured against in the
benchmark harness, and the fallback for heavily filtered queries.
"""

from __future__ import annotations

from collections.abc import Sequence

from .distance import METRICS, Vector, distance, validate_vector


class ExactIndex:
    def __init__(self, dim: int, metric: str = "cosine") -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")
        self.dim = dim
        self.metric = metric
        self._vectors: dict[str, Vector] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def __contains__(self, node_id: str) -> bool:
        return node_id in self._vectors

    def insert(self, node_id: str, vector: Sequence[float]) -> None:
        if node_id in self._vectors:
            raise KeyError(f"duplicate id {node_id!r}")
        self._vectors[node_id] = validate_vector(vector, self.dim)

    def delete(self, node_id: str) -> None:
        del self._vectors[node_id]

    def update(self, node_id: str, vector: Sequence[float]) -> None:
        if node_id not in self._vectors:
            raise KeyError(f"unknown id {node_id!r}")
        self._vectors[node_id] = validate_vector(vector, self.dim)

    def search(
        self, query: Sequence[float], k: int = 10
    ) -> list[tuple[str, float]]:
        if k <= 0:
            raise ValueError("k must be positive")
        vec = validate_vector(query, self.dim)
        scored = [
            (node_id, distance(self.metric, vec, stored))
            for node_id, stored in self._vectors.items()
        ]
        scored.sort(key=lambda item: item[1])
        return scored[:k]
