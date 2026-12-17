# HNSW Vector Database

A vector database with a **Hierarchical Navigable Small World (HNSW)**
approximate nearest-neighbour index implemented **from scratch in pure
Python** — no numpy, no FAISS, no hnswlib. The core index is
standard-library only; FastAPI is used solely for the optional HTTP
service.

Built to understand, end to end, what production vector databases
(Qdrant, Weaviate, pgvector's HNSW) actually do under the hood:
multi-layer proximity graphs, greedy layer descent, beam search,
diversity-based neighbour selection, and the recall/latency trade-off
you tune with `M`, `efConstruction`, and `efSearch`.

## Features

- **HNSW index from scratch** — geometric level assignment
  (`P(level ≥ l) = M^-l`), greedy descent through sparse upper layers,
  beam search (`ef`) on layer 0, neighbour-selection heuristic that
  keeps edges pointing in diverse directions, bidirectional linking
  with degree caps (`M` per layer, `2M` on layer 0).
- **Three metrics** — cosine (unit-normalised hot path: one dot
  product per distance), euclidean, dot product.
- **Exact brute-force baseline** with the same interface, used as
  ground truth for recall measurement and as the fallback for
  highly selective filters.
- **Metadata + filtering** — Mongo-style filters (`$eq/$ne/$gt/$gte/
  $lt/$lte/$in/$nin`, implicit AND). Filtered search over-fetches from
  the graph and falls back to an exact filtered scan when the filter
  is very selective, so it never silently drops matches.
- **Delete / update** — true removal from the graph (entry point is
  re-elected if deleted), in-place vector replacement.
- **Persistence** — the whole database, graph structure included,
  saves to JSON atomically and reloads with identical search results.
- **Benchmark harness** — recall@k and latency vs exact search on
  seeded synthetic clustered vectors (labelled synthetic; numbers
  below are from an actual run, see *Benchmark*).
- **FastAPI service + CLI demo**, 50 tests, CI on Python 3.11/3.12.

## How HNSW works here

```
layer 2   o-------------------------o            sparse express lanes
layer 1   o------o------o-----------o------o
layer 0   o--o--o--o--o--o--o--o--o--o--o--o     every vector, degree ≤ 2M
          ^ entry point: greedy walk per layer, then beam search (ef)
```

1. Each inserted vector draws a random maximum layer from a geometric
   distribution, so upper layers stay exponentially sparser.
2. Search starts at the entry point on the top layer and greedily
   walks to the closest reachable node, then drops a layer and
   repeats — long hops first, fine-grained steps last.
3. On layer 0 it switches to a beam search of width `efSearch`,
   keeping the best candidates seen so far.
4. Insertion connects the new node on every layer it occupies.
   Neighbours are chosen with the diversity heuristic: a candidate is
   kept only if it is closer to the new node than to any
   already-selected neighbour, which avoids wasting all edges on one
   tight cluster.

### Tuning knobs

| Parameter | Effect | Cost |
|---|---|---|
| `m` (default 16) | Graph connectivity → recall | Memory, build time |
| `ef_construction` (default 200) | Graph quality at insert time | Build time |
| `ef_search` (default 50) | Recall at query time, tunable per query | Query latency |

## Quickstart

```bash
pip install -e ".[dev]"
hnsw-demo              # end-to-end walkthrough
hnsw-demo benchmark    # recall/latency table vs brute force
python -m pytest       # 50 tests
```

```python
from hnsw_vector_db import VectorDatabase

db = VectorDatabase(dim=384, metric="cosine", m=16,
                    ef_construction=200, ef_search=50)
db.insert("doc-1", embedding, {"topic": "rag", "year": 2026})
db.upsert("doc-2", embedding2, {"topic": "agents", "year": 2025})

results = db.search(query_embedding, k=10,
                    filter={"topic": "rag", "year": {"$gte": 2025}})
for r in results:
    print(r.id, round(r.distance, 4), r.metadata)

db.delete("doc-1")
db.save("vectors.json")
db = VectorDatabase.load("vectors.json")   # identical search results
```

HTTP service:

```bash
HNSW_DIM=384 uvicorn hnsw_vector_db.api:app --port 8000
curl -X POST localhost:8000/vectors -H 'content-type: application/json' \
  -d '{"id": "doc-1", "vector": [0.1, "..."], "metadata": {"topic": "rag"}}'
curl -X POST localhost:8000/search -H 'content-type: application/json' \
  -d '{"vector": [0.1, "..."], "k": 10, "filter": {"topic": "rag"}}'
```

## Demo

Actual output of `hnsw-demo` (500 seeded synthetic vectors, dim 32):

```
Inserted 500 synthetic vectors (dim=32)
Graph: max_level=2 nodes_per_layer=[500, 33, 5] edges=14378

Top 5 neighbours of doc-0:
  doc-0    dist=0.0000  {'topic': 'agents', 'year': 2024}
  doc-80   dist=0.0908  {'topic': 'agents', 'year': 2026}
  doc-320  dist=0.1025  {'topic': 'agents', 'year': 2024}
  doc-135  dist=0.1051  {'topic': 'agents', 'year': 2025}
  doc-340  dist=0.1062  {'topic': 'agents', 'year': 2026}

Top 3 with filter topic=rag, year>=2025:
  doc-251  dist=0.9386  {'topic': 'rag', 'year': 2026}
  doc-281  dist=0.9476  {'topic': 'rag', 'year': 2026}
  doc-61   dist=0.9534  {'topic': 'rag', 'year': 2025}

After delete(doc-0) + metadata update(doc-1): size=499
Save/load round-trip preserves search results: True
```

## Benchmark

Seeded **synthetic** clustered Gaussian vectors (50 clusters, dim 64),
100 queries per row, recall@10 measured against exact brute-force
search on the same data. Measured on the development VM (pure Python,
single thread) — absolute numbers will differ on your hardware; the
shape of the trade-off is the point.

| Vectors | Dim | k | M | efConstruction | efSearch | recall@k | HNSW mean ms | HNSW p95 ms | Exact mean ms | Speedup | Build s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 64 | 10 | 16 | 100 | 50 | 1.000 | 2.294 | 3.150 | 15.979 | 7.0x | 6.01 |
| 5,000 | 64 | 10 | 16 | 100 | 50 | 0.950 | 1.975 | 2.803 | 84.011 | 42.5x | 32.78 |
| 5,000 | 64 | 10 | 16 | 100 | 100 | 0.980 | 2.772 | 4.405 | 88.592 | 32.0x | 30.33 |
| 10,000 | 64 | 10 | 16 | 100 | 50 | 0.955 | 3.273 | 5.300 | 176.518 | 53.9x | 66.73 |

Reading the table: recall stays near-perfect while HNSW query latency
grows far more slowly than the exact scan, and raising `efSearch`
buys recall back at query time without rebuilding the index. Build
time is the honest cost of pure Python — a native implementation
(hnswlib/FAISS) builds orders of magnitude faster.

## Project layout

```
src/hnsw_vector_db/
  hnsw.py       # the index: levels, greedy descent, beam search, heuristic
  exact.py      # brute-force baseline (ground truth)
  database.py   # metadata, filters, delete/update, JSON persistence
  benchmark.py  # synthetic data + recall/latency harness
  distance.py   # cosine / euclidean / dot
  api.py        # FastAPI service
  cli.py        # hnsw-demo / hnsw-demo benchmark
tests/          # 50 tests: index, filters, persistence, benchmark, API
examples/       # runnable quickstart
```

## Limitations (honest list)

- **Pure Python**: build and query are far slower than native
  libraries; this is a correctness/learning implementation, not a
  FAISS replacement. Practical scale here is tens of thousands of
  vectors, not millions.
- **Single process, in-memory**: no sharding, replication, WAL, or
  concurrent-writer safety. Persistence is a full JSON snapshot.
- **Delete** removes edges immediately; heavy delete churn can
  degrade graph navigability over time (production systems use
  tombstones + periodic rebuilds).
- **Filtered search** over-fetches and may fall back to an exact scan
  for very selective filters — correct, but latency degrades toward
  brute force in that regime.
- Benchmark data is synthetic clustered Gaussians, not real
  embeddings; recall on real embedding distributions will differ.

## License

MIT © 2026 Shashank Narayandas
