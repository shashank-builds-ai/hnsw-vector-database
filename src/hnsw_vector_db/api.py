"""FastAPI service over a single in-memory VectorDatabase.

Run with: ``uvicorn hnsw_vector_db.api:app --port 8000``
Dimension/metric are fixed at startup via environment variables
``HNSW_DIM`` (default 64) and ``HNSW_METRIC`` (default cosine).
"""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .database import VectorDatabase

db = VectorDatabase(
    dim=int(os.environ.get("HNSW_DIM", "64")),
    metric=os.environ.get("HNSW_METRIC", "cosine"),
)

app = FastAPI(title="HNSW Vector Database", version="0.1.0")


class UpsertRequest(BaseModel):
    id: str
    vector: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    vector: list[float]
    k: int = 10
    filter: dict[str, Any] | None = None
    ef_search: int | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "size": len(db), "dim": db.index.dim}


@app.get("/stats")
def stats() -> dict[str, Any]:
    return db.stats()


@app.post("/vectors", status_code=201)
def upsert(request: UpsertRequest) -> dict[str, Any]:
    try:
        db.upsert(request.id, request.vector, request.metadata)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"id": request.id, "size": len(db)}


@app.get("/vectors/{record_id}")
def get_vector(record_id: str) -> dict[str, Any]:
    record = db.get(record_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown id {record_id!r}")
    vector, metadata = record
    return {"id": record_id, "vector": list(vector), "metadata": metadata}


@app.delete("/vectors/{record_id}")
def delete_vector(record_id: str) -> dict[str, Any]:
    try:
        db.delete(record_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"unknown id {record_id!r}") from exc
    return {"deleted": record_id, "size": len(db)}


@app.post("/search")
def search(request: SearchRequest) -> dict[str, Any]:
    try:
        results = db.search(
            request.vector, k=request.k,
            filter=request.filter, ef_search=request.ef_search,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "results": [
            {"id": r.id, "distance": r.distance, "metadata": r.metadata}
            for r in results
        ]
    }
