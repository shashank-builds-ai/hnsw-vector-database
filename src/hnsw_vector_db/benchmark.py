"""Recall/latency benchmark: HNSW vs exact brute force.

Data is seeded synthetic clustered Gaussians (labelled as such wherever
results are reported). Clustered data mimics embedding spaces better
than uniform random points, where nearest neighbours are ill-defined.
"""

from __future__ import annotations

import random
import statistics
import time
from dataclasses import dataclass

from .exact import ExactIndex
from .hnsw import HNSWIndex


def clustered_vectors(
    n: int, dim: int, clusters: int = 50, seed: int = 7, spread: float = 0.35
) -> list[tuple[float, ...]]:
    rng = random.Random(seed)
    centres = [
        tuple(rng.gauss(0.0, 1.0) for _ in range(dim)) for _ in range(clusters)
    ]
    return [
        tuple(c + rng.gauss(0.0, spread) for c in centres[i % clusters])
        for i in range(n)
    ]


@dataclass
class BenchmarkResult:
    n: int
    dim: int
    queries: int
    k: int
    m: int
    ef_construction: int
    ef_search: int
    build_seconds: float
    recall_at_k: float
    hnsw_mean_ms: float
    hnsw_p95_ms: float
    exact_mean_ms: float
    exact_p95_ms: float

    @property
    def speedup(self) -> float:
        return self.exact_mean_ms / self.hnsw_mean_ms if self.hnsw_mean_ms else 0.0

    def as_row(self) -> str:
        return (
            f"| {self.n:,} | {self.dim} | {self.k} | {self.m} | "
            f"{self.ef_construction} | {self.ef_search} | "
            f"{self.recall_at_k:.3f} | {self.hnsw_mean_ms:.3f} | "
            f"{self.hnsw_p95_ms:.3f} | {self.exact_mean_ms:.3f} | "
            f"{self.speedup:.1f}x | {self.build_seconds:.2f} |"
        )


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(pct / 100.0 * (len(ordered) - 1))))
    return ordered[index]


def run_benchmark(
    n: int = 10_000,
    dim: int = 64,
    queries: int = 200,
    k: int = 10,
    m: int = 16,
    ef_construction: int = 200,
    ef_search: int = 50,
    metric: str = "cosine",
    seed: int = 7,
) -> BenchmarkResult:
    vectors = clustered_vectors(n, dim, seed=seed)
    query_vectors = clustered_vectors(queries, dim, seed=seed + 1)
    # Queries drawn from the same centres family but a different stream:
    # regenerate around stored points so neighbours genuinely exist.
    rng = random.Random(seed + 2)
    query_vectors = [
        tuple(v + rng.gauss(0.0, 0.05) for v in vectors[rng.randrange(n)])
        for _ in range(queries)
    ]

    exact = ExactIndex(dim=dim, metric=metric)
    for i, vector in enumerate(vectors):
        exact.insert(str(i), vector)

    hnsw = HNSWIndex(
        dim=dim, metric=metric, m=m,
        ef_construction=ef_construction, ef_search=ef_search, seed=seed,
    )
    start = time.perf_counter()
    for i, vector in enumerate(vectors):
        hnsw.insert(str(i), vector)
    build_seconds = time.perf_counter() - start

    recalls: list[float] = []
    hnsw_ms: list[float] = []
    exact_ms: list[float] = []
    for query in query_vectors:
        start = time.perf_counter()
        truth = {rid for rid, _ in exact.search(query, k=k)}
        exact_ms.append((time.perf_counter() - start) * 1000.0)

        start = time.perf_counter()
        found = {rid for rid, _ in hnsw.search(query, k=k)}
        hnsw_ms.append((time.perf_counter() - start) * 1000.0)

        recalls.append(len(truth & found) / k)

    return BenchmarkResult(
        n=n, dim=dim, queries=queries, k=k, m=m,
        ef_construction=ef_construction, ef_search=ef_search,
        build_seconds=build_seconds,
        recall_at_k=statistics.fmean(recalls),
        hnsw_mean_ms=statistics.fmean(hnsw_ms),
        hnsw_p95_ms=_percentile(hnsw_ms, 95),
        exact_mean_ms=statistics.fmean(exact_ms),
        exact_p95_ms=_percentile(exact_ms, 95),
    )


TABLE_HEADER = (
    "| Vectors | Dim | k | M | efConstruction | efSearch | recall@k | "
    "HNSW mean ms | HNSW p95 ms | Exact mean ms | Speedup | Build s |\n"
    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
)
