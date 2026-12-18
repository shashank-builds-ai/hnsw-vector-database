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

Records can also be soft-deleted (``soft_delete``): the record is
hidden from ``get``/``search``/``len`` but its node stays in the
graph as a navigation waypoint and its metadata is retained, so
``restore`` brings it back exactly as it was. ``compact`` rebuilds
the graph from live records and drops tombstoned metadata for good.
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

    @property
    def tombstone_count(self) -> int:
        return self._index.tombstone_count

    def is_deleted(self, record_id: str) -> bool:
        """True if ``record_id`` exists but is soft-deleted."""
        return self._index.is_deleted(record_id)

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
        if record_id in self._index or self._index.is_deleted(record_id):
            # update() also revives a soft-deleted record.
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
        """Hard-delete a record (live or soft-deleted) and its metadata."""
        self._index.delete(record_id)
        del self._metadata[record_id]

    def soft_delete(self, record_id: str) -> None:
        """Hide a record without tearing it out of the graph.

        Metadata is retained, so :meth:`restore` is exact; the node
        remains usable as a search waypoint in the meantime.
        """
        self._index.soft_delete(record_id)

    def restore(self, record_id: str) -> None:
        """Undo :meth:`soft_delete`."""
        self._index.restore(record_id)

    def compact(self) -> int:
        """Rebuild the graph from live records; drop tombstones.

        Returns how many soft-deleted records were permanently
        removed (graph node and metadata). No-op returning 0 when
        there are no tombstones.
        """
        deleted = self._index.deleted_ids()
        removed = self._index.compact()
        for record_id in deleted:
            self._metadata.pop(record_id, None)
        return removed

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
            if not self._index.is_deleted(rid)
            and _matches(self._metadata[rid], filter)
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
