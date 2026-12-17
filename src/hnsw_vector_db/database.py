"""VectorDatabase: HNSW index + metadata records + JSON persistence.

Metadata filters use a small Mongo-style dialect::

    {"category": "docs"}                       # equality
    {"year": {"$gte": 2024}}                   # comparison
    {"tag": {"$in": ["ai", "ml"]}}             # membership
    {"category": "docs", "year": {"$lt": 2026}}  # implicit AND

Filtered search over-fetches from the graph (doubling the candidate pool)
until enough records pass the filter. If the pool would have to cover
the whole collection, it falls back to an exact filtered scan, so a
filtered query never silently returns fewer than ``k`` matches that
exist — it just gets slower as the filter gets more selective.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .distance import distance, validate_vector
from .hnsw import HNSWIndex

_FORMAT_VERSION = 1


@dataclass(frozen=True)
class SearchResult:
    id: str
    distance: float
    metadata: dict[str, Any]


def _matches(metadata: dict[str, Any], filter_: dict[str, Any]) -> bool:
    for key, condition in filter_.items():
        if key not in metadata:
            return False
        value = metadata[key]
        if isinstance(condition, dict):
            for op, operand in condition.items():
                if op == "$eq" and not value == operand:
                    return False
                elif op == "$ne" and not value != operand:
                    return False
                elif op == "$gt" and not value > operand:
                    return False
                elif op == "$gte" and not value >= operand:
                    return False
                elif op == "$lt" and not value < operand:
                    return False
                elif op == "$lte" and not value <= operand:
                    return False
                elif op == "$in" and value not in operand:
                    return False
                elif op == "$nin" and value in operand:
                    return False
                elif op not in {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin"}:
                    raise ValueError(f"unsupported filter operator {op!r}")
        elif value != condition:
            return False
    return True


class VectorDatabase:
    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int = 42,
    ) -> None:
        self._index = HNSWIndex(
            dim=dim,
            metric=metric,
            m=m,
            ef_construction=ef_construction,
            ef_search=ef_search,
            seed=seed,
        )
        self._metadata: dict[str, dict[str, Any]] = {}

    # -- introspection -----------------------------------------------------
    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, record_id: str) -> bool:
        return record_id in self._index

    @property
    def index(self) -> HNSWIndex:
        return self._index

    def stats(self) -> dict:
        return self._index.stats()

    def get(self, record_id: str) -> tuple[tuple[float, ...], dict[str, Any]] | None:
        if record_id not in self._index:
            return None
        return self._index.vector_of(record_id), dict(self._metadata[record_id])

    # -- mutation ------------------------------------------------------------
    def insert(
        self,
        record_id: str,
        vector: Sequence[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._index.insert(record_id, vector)
        self._metadata[record_id] = dict(metadata or {})

    def upsert(
        self,
        record_id: str,
        vector: Sequence[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if record_id in self._index:
            self._index.update(record_id, vector)
        else:
            self._index.insert(record_id, vector)
        self._metadata[record_id] = dict(metadata or {})

    def update(
        self,
        record_id: str,
        vector: Sequence[float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if record_id not in self._index:
            raise KeyError(f"unknown id {record_id!r}")
        if vector is not None:
            self._index.update(record_id, vector)
        if metadata is not None:
            self._metadata[record_id] = dict(metadata)

    def delete(self, record_id: str) -> None:
        self._index.delete(record_id)
        del self._metadata[record_id]

    # -- query -----------------------------------------------------------------
    def search(
        self,
        query: Sequence[float],
        k: int = 10,
        filter: dict[str, Any] | None = None,
        ef_search: int | None = None,
    ) -> list[SearchResult]:
        if k <= 0:
            raise ValueError("k must be positive")
        vec = validate_vector(query, self._index.dim)
        if len(self) == 0:
            return []
        if not filter:
            return [
                SearchResult(id=rid, distance=d, metadata=dict(self._metadata[rid]))
                for rid, d in self._index.search(vec, k=k, ef_search=ef_search)
            ]

        pool = k
        while pool < len(self):
            candidates = self._index.search(
                vec, k=pool, ef_search=max(ef_search or 0, pool)
            )
            matched = [
                SearchResult(id=rid, distance=d, metadata=dict(self._metadata[rid]))
                for rid, d in candidates
                if _matches(self._metadata[rid], filter)
            ]
            if len(matched) >= k:
                return matched[:k]
            pool *= 4
        # Selective filter: exact scan guarantees we find every match.
        exact = [
            SearchResult(
                id=rid,
                distance=distance(self._index.metric, vec, self._index.vector_of(rid)),
                metadata=dict(self._metadata[rid]),
            )
            for rid in self._metadata
            if _matches(self._metadata[rid], filter)
        ]
        exact.sort(key=lambda result: result.distance)
        return exact[:k]

    # -- persistence -------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Write the full database (graph included) as JSON, atomically."""
        payload = {
            "format_version": _FORMAT_VERSION,
            "index": self._index.export_state(),
            "metadata": self._metadata,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            os.replace(tmp_name, path)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    @classmethod
    def load(cls, path: str | Path, seed: int = 42) -> VectorDatabase:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") != _FORMAT_VERSION:
            raise ValueError(f"unsupported format_version {payload.get('format_version')!r}")
        index = HNSWIndex.from_state(payload["index"], seed=seed)
        db = cls.__new__(cls)
        db._index = index
        db._metadata = {rid: dict(meta) for rid, meta in payload["metadata"].items()}
        if set(db._metadata) != set(index._nodes):
            raise ValueError("corrupt database file: metadata/index id mismatch")
        return db
