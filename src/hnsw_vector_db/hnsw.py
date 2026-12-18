"""HNSW approximate nearest-neighbour index, implemented from scratch.

Hierarchical Navigable Small World graphs organise vectors into stacked
proximity graphs. Upper layers are sparse "express lanes" containing a
random subset of points; layer 0 contains every point. Search starts at
the entry point on the top layer, greedily walks to the closest point it
can reach, drops a layer, and repeats, finishing with a wider beam
search on layer 0.

Key parameters:

- ``m``: maximum neighbours kept per node per layer (layer 0 allows
  ``2 * m``). Higher ``m`` improves recall and costs memory/build time.
- ``ef_construction``: beam width while inserting. Higher builds a
  better graph, more slowly.
- ``ef_search``: beam width while querying. Higher improves recall at
  query time; can be raised per query without rebuilding.

Deletion comes in two flavours. ``delete`` removes a node and its
edges immediately. ``soft_delete`` instead leaves a *tombstone*: the
node stays in the graph as a navigation waypoint (so heavy delete
churn does not tear holes in the graph's connectivity) but is
invisible to ``len``/``in``/``search`` until ``restore`` brings it
back or ``compact`` rebuilds the graph from live vectors only,
dropping every tombstone. This mirrors how production HNSW stores
handle deletes.

Neighbour selection uses the diversity heuristic from the HNSW paper
(Malkov & Yashunin, 2016): a candidate is kept only if it is closer to
the new node than to any already-selected neighbour, which keeps edges
pointing in varied directions instead of clustering in one direction.
"""

from __future__ import annotations

import heapq
import math
import random
from operator import mul
from collections.abc import Sequence
from dataclasses import dataclass, field

from .distance import METRICS, Vector, norm, validate_vector

NodeId = str


@dataclass
class _Node:
    vector: Vector
    level: int
    vec_norm: float = 0.0
    unit: Vector = ()  # L2-normalised copy, used by the cosine hot path
    # neighbours[layer] = set of node ids linked at that layer.
    neighbours: list[set[NodeId]] = field(default_factory=list)
    deleted: bool = False  # tombstone: navigable, but not a live result


class HNSWIndex:
    """A multi-layer proximity graph over string ids."""

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int = 42,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")
        if m < 2:
            raise ValueError("m must be at least 2")
        if ef_construction < 1 or ef_search < 1:
            raise ValueError("ef values must be at least 1")
        self.dim = dim
        self.metric = metric
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._seed = seed
        self._rng = random.Random(seed)
        self._level_multiplier = 1.0 / math.log(m)
        self._nodes: dict[NodeId, _Node] = {}
        self._entry_point: NodeId | None = None
        self._max_level = -1
        self._tombstones: set[NodeId] = set()

    # -- introspection ---------------------------------------------------
    def __len__(self) -> int:
        """Number of *live* nodes (tombstones are not counted)."""
        return len(self._nodes) - len(self._tombstones)

    def __contains__(self, node_id: NodeId) -> bool:
        return node_id in self._nodes and node_id not in self._tombstones

    @property
    def tombstone_count(self) -> int:
        return len(self._tombstones)

    def is_deleted(self, node_id: NodeId) -> bool:
        """True if ``node_id`` exists but is soft-deleted."""
        return node_id in self._tombstones

    def deleted_ids(self) -> list[NodeId]:
        """Soft-deleted ids, in insertion order."""
        return [nid for nid in self._nodes if nid in self._tombstones]

    def _live_node(self, node_id: NodeId) -> _Node:
        # Tombstones are invisible through the public introspection API.
        if node_id in self._tombstones:
            raise KeyError(f"unknown id {node_id!r} (soft-deleted)")
        return self._nodes[node_id]

    @property
    def entry_point(self) -> NodeId | None:
        return self._entry_point

    @property
    def max_level(self) -> int:
        return self._max_level

    def vector_of(self, node_id: NodeId) -> Vector:
        return self._live_node(node_id).vector

    def level_of(self, node_id: NodeId) -> int:
        return self._live_node(node_id).level

    def degree(self, node_id: NodeId, layer: int = 0) -> int:
        node = self._live_node(node_id)
        return len(node.neighbours[layer]) if layer <= node.level else 0

    def stats(self) -> dict:
        per_layer = [0] * (self._max_level + 1)
        edges = 0
        for node_id, node in self._nodes.items():
            for layer in range(node.level + 1):
                if node_id not in self._tombstones:
                    per_layer[layer] += 1
                edges += len(node.neighbours[layer])
        return {
            "size": len(self),
            "tombstones": len(self._tombstones),
            "total_nodes": len(self._nodes),
            "dim": self.dim,
            "metric": self.metric,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "max_level": self._max_level,
            "nodes_per_layer": per_layer,
            "directed_edges": edges,
            "entry_point": self._entry_point,
        }

    # -- internals ---------------------------------------------------------
    def _dist(self, query: Vector, query_norm: float, node: _Node) -> float:
        # Hot path: norms are cached per node, never recomputed.
        if self.metric == "cosine":
            # ``query`` arrives pre-normalised and node.unit is unit length,
            # so cosine distance is a single dot product.
            if query_norm == 0.0 or node.vec_norm == 0.0:
                raise ValueError("cosine distance is undefined for a zero vector")
            sim = sum(map(mul, query, node.unit))
            return 1.0 - max(-1.0, min(1.0, sim))
        if self.metric == "euclidean":
            return math.dist(query, node.vector)
        return -sum(map(mul, query, node.vector))

    def _prepare_query(self, vec: Vector) -> tuple[Vector, float]:
        qnorm = norm(vec)
        if self.metric == "cosine":
            if qnorm == 0.0:
                raise ValueError("cosine distance is undefined for a zero vector")
            return tuple(v / qnorm for v in vec), qnorm
        return vec, qnorm

    def _random_level(self) -> int:
        # Geometric distribution: P(level >= l) = m^-l.
        return int(-math.log(1.0 - self._rng.random()) * self._level_multiplier)

    def _max_neighbours(self, layer: int) -> int:
        return 2 * self.m if layer == 0 else self.m

    def _greedy_descend(self, query: Vector, qnorm: float, entry: NodeId, layer: int) -> NodeId:
        """Walk to the closest reachable node on one layer (beam width 1)."""
        current = entry
        current_dist = self._dist(query, qnorm, self._nodes[current])
        improved = True
        while improved:
            improved = False
            for neighbour in self._nodes[current].neighbours[layer]:
                d = self._dist(query, qnorm, self._nodes[neighbour])
                if d < current_dist:
                    current, current_dist, improved = neighbour, d, True
        return current

    def _search_layer(
        self, query: Vector, qnorm: float, entry_points: list[NodeId], ef: int, layer: int
    ) -> list[tuple[float, NodeId]]:
        """Beam search on one layer; returns up to ``ef`` (distance, id)."""
        visited: set[NodeId] = set(entry_points)
        # candidates: min-heap by distance; results: max-heap via negation.
        candidates: list[tuple[float, NodeId]] = []
        results: list[tuple[float, NodeId]] = []
        for entry in entry_points:
            d = self._dist(query, qnorm, self._nodes[entry])
            heapq.heappush(candidates, (d, entry))
            heapq.heappush(results, (-d, entry))
        while candidates:
            dist, current = heapq.heappop(candidates)
            worst = -results[0][0]
            if dist > worst and len(results) >= ef:
                break
            for neighbour in self._nodes[current].neighbours[layer]:
                if neighbour in visited:
                    continue
                visited.add(neighbour)
                d = self._dist(query, qnorm, self._nodes[neighbour])
                if len(results) < ef or d < -results[0][0]:
                    heapq.heappush(candidates, (d, neighbour))
                    heapq.heappush(results, (-d, neighbour))
                    if len(results) > ef:
                        heapq.heappop(results)
        return sorted((-neg_d, node_id) for neg_d, node_id in results)

    def _select_neighbours(
        self, query: Vector, candidates: list[tuple[float, NodeId]], limit: int
    ) -> list[NodeId]:
        """Diversity heuristic: keep candidates that add a new direction."""
        selected: list[NodeId] = []
        # Only the closest few multiples of the limit can plausibly be
        # selected; capping the pool keeps insertion fast in pure Python.
        pool = sorted(candidates)[: max(limit * 3, limit)]
        for dist, candidate in pool:
            if len(selected) >= limit:
                break
            candidate_node = self._nodes[candidate]
            if all(
                dist < self._dist(candidate_node.unit if self.metric == 'cosine' else candidate_node.vector, candidate_node.vec_norm,
                                  self._nodes[kept])
                for kept in selected
            ):
                selected.append(candidate)
        # Backfill with the closest leftovers if the heuristic was strict,
        # so sparse regions still get a usable degree.
        if len(selected) < min(limit, len(pool)):
            for _, candidate in pool:
                if candidate not in selected:
                    selected.append(candidate)
                if len(selected) >= limit:
                    break
        return selected

    def _connect(self, node_id: NodeId, layer: int, neighbours: list[NodeId]) -> None:
        node = self._nodes[node_id]
        node.neighbours[layer] = set(neighbours)
        limit = self._max_neighbours(layer)
        for neighbour in neighbours:
            neighbour_node = self._nodes[neighbour]
            neighbour_node.neighbours[layer].add(node_id)
            if len(neighbour_node.neighbours[layer]) > limit:
                candidates = [
                    (self._dist(neighbour_node.unit if self.metric == 'cosine' else neighbour_node.vector, neighbour_node.vec_norm, self._nodes[other]), other)
                    for other in neighbour_node.neighbours[layer]
                ]
                # Overflow pruning keeps the closest links (the diversity
                # heuristic already shaped this node's own edge choices).
                kept = [nid for _, nid in sorted(candidates)[:limit]]
                removed = neighbour_node.neighbours[layer] - set(kept)
                neighbour_node.neighbours[layer] = set(kept)
                for other in removed:
                    self._nodes[other].neighbours[layer].discard(neighbour)

    # -- mutation ------------------------------------------------------------
    def insert(self, node_id: NodeId, vector: Sequence[float]) -> None:
        if node_id in self._tombstones:
            raise KeyError(
                f"duplicate id {node_id!r} (soft-deleted); "
                "use restore(), update(), or compact() first"
            )
        if node_id in self._nodes:
            raise KeyError(f"duplicate id {node_id!r}; use update() to replace")
        vec = validate_vector(vector, self.dim)
        level = self._random_level()
        vec_norm = norm(vec)
        unit = tuple(v / vec_norm for v in vec) if vec_norm else vec
        node = _Node(vector=vec, level=level, vec_norm=vec_norm, unit=unit,
                     neighbours=[set() for _ in range(level + 1)])
        self._nodes[node_id] = node

        if self._entry_point is None:
            self._entry_point = node_id
            self._max_level = level
            return

        qvec, _ = self._prepare_query(vec)
        entry = self._entry_point
        # Descend through layers above the new node's level greedily.
        for layer in range(self._max_level, level, -1):
            entry = self._greedy_descend(qvec, node.vec_norm, entry, layer)
        # Connect on every layer the new node participates in.
        entry_points = [entry]
        for layer in range(min(level, self._max_level), -1, -1):
            found = self._search_layer(qvec, node.vec_norm, entry_points, self.ef_construction, layer)
            neighbours = self._select_neighbours(
                qvec,
                [(d, nid) for d, nid in found if nid != node_id],
                self._max_neighbours(layer),
            )
            self._connect(node_id, layer, neighbours)
            entry_points = [nid for _, nid in found] or entry_points

        if level > self._max_level:
            self._max_level = level
            self._entry_point = node_id

    def delete(self, node_id: NodeId) -> None:
        """Hard-delete: remove the node and every edge touching it.

        Works on live and soft-deleted nodes alike. Prefer
        :meth:`soft_delete` under delete churn; hard removal can
        disconnect regions of the graph until new inserts re-link them.
        """
        node = self._nodes.pop(node_id)  # KeyError if missing, by design.
        self._tombstones.discard(node_id)
        for layer in range(node.level + 1):
            for neighbour in node.neighbours[layer]:
                self._nodes[neighbour].neighbours[layer].discard(node_id)
        if not self._nodes:
            self._entry_point = None
            self._max_level = -1
        elif node_id == self._entry_point:
            # Promote the highest-level survivor to entry point.
            self._entry_point = max(self._nodes, key=lambda nid: self._nodes[nid].level)
            self._max_level = self._nodes[self._entry_point].level

    def soft_delete(self, node_id: NodeId) -> None:
        """Tombstone ``node_id``: hidden from results, kept for navigation.

        The node's edges stay intact, so searches can still route
        through it; it simply never appears in results and does not
        count toward ``len``. Undo with :meth:`restore`, or drop all
        tombstones at once with :meth:`compact`.
        """
        if node_id in self._tombstones:
            raise KeyError(f"unknown id {node_id!r} (already soft-deleted)")
        node = self._nodes[node_id]  # KeyError if missing, by design.
        node.deleted = True
        self._tombstones.add(node_id)

    def restore(self, node_id: NodeId) -> None:
        """Undo a :meth:`soft_delete`, making the node live again."""
        if node_id not in self._tombstones:
            if node_id in self._nodes:
                raise KeyError(f"id {node_id!r} is not soft-deleted")
            raise KeyError(f"unknown id {node_id!r}")
        self._nodes[node_id].deleted = False
        self._tombstones.discard(node_id)

    def compact(self) -> int:
        """Rebuild the graph from live vectors, dropping all tombstones.

        Returns the number of tombstones removed (0, and no rebuild,
        when there are none). Live vectors are re-inserted in their
        original insertion order into a fresh graph with the same
        parameters and seed, so compaction is deterministic. This is
        the periodic-rebuild step production stores run once the
        tombstone fraction grows large enough to waste search effort.
        """
        removed = len(self._tombstones)
        if not removed:
            return 0
        live = [
            (node_id, node.vector)
            for node_id, node in self._nodes.items()
            if node_id not in self._tombstones
        ]
        fresh = HNSWIndex(
            dim=self.dim,
            metric=self.metric,
            m=self.m,
            ef_construction=self.ef_construction,
            ef_search=self.ef_search,
            seed=self._seed,
        )
        for node_id, vector in live:
            fresh.insert(node_id, vector)
        self._nodes = fresh._nodes
        self._entry_point = fresh._entry_point
        self._max_level = fresh._max_level
        self._rng = fresh._rng
        self._tombstones = set()
        return removed

    def update(self, node_id: NodeId, vector: Sequence[float]) -> None:
        """Replace a vector in place (delete + re-insert at a fresh level).

        Updating a soft-deleted id revives it with the new vector.
        """
        if node_id not in self._nodes:
            raise KeyError(f"unknown id {node_id!r}")
        validate_vector(vector, self.dim)
        self.delete(node_id)
        self.insert(node_id, vector)

    # -- query -----------------------------------------------------------------
    def search(
        self, query: Sequence[float], k: int = 10, ef_search: int | None = None
    ) -> list[tuple[NodeId, float]]:
        """Return up to ``k`` (id, distance) pairs, closest first."""
        if k <= 0:
            raise ValueError("k must be positive")
        vec = validate_vector(query, self.dim)
        if self._entry_point is None or len(self) == 0:
            return []
        ef = max(ef_search if ef_search is not None else self.ef_search, k)
        vec, qnorm = self._prepare_query(vec)
        entry = self._entry_point
        # The entry point (and any node routed through) may be a
        # tombstone; that is fine for navigation, results filter below.
        for layer in range(self._max_level, 0, -1):
            entry = self._greedy_descend(vec, qnorm, entry, layer)
        total = len(self._nodes)
        while True:
            found = self._search_layer(vec, qnorm, [entry], ef, 0)
            live = [
                (node_id, dist)
                for dist, node_id in found
                if node_id not in self._tombstones
            ]
            # Correct top-k semantics: if tombstones ate into the beam,
            # widen it and search again rather than returning < k live
            # results that exist. Terminates at ef >= total nodes.
            if len(live) >= k or ef >= total:
                return live[:k]
            ef = min(total, max(ef + 1, ef * 2))

    # -- persistence helpers (used by VectorDatabase) ----------------------------
    def export_state(self) -> dict:
        return {
            "dim": self.dim,
            "metric": self.metric,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "entry_point": self._entry_point,
            "max_level": self._max_level,
            "nodes": {
                node_id: {
                    "vector": list(node.vector),
                    "level": node.level,
                    "neighbours": [sorted(s) for s in node.neighbours],
                    "deleted": node.deleted,
                }
                for node_id, node in self._nodes.items()
            },
        }

    @classmethod
    def from_state(cls, state: dict, seed: int = 42) -> HNSWIndex:
        index = cls(
            dim=state["dim"],
            metric=state["metric"],
            m=state["m"],
            ef_construction=state["ef_construction"],
            ef_search=state["ef_search"],
            seed=seed,
        )
        for node_id, raw in state["nodes"].items():
            vec = validate_vector(raw["vector"], index.dim)
            index._nodes[node_id] = _Node(
                vector=vec,
                level=int(raw["level"]),
                vec_norm=norm(vec),
                unit=tuple(v / norm(vec) for v in vec) if norm(vec) else vec,
                neighbours=[set(layer) for layer in raw["neighbours"]],
                # Older snapshots have no "deleted" key: all live.
                deleted=bool(raw.get("deleted", False)),
            )
            if index._nodes[node_id].deleted:
                index._tombstones.add(node_id)
        index._entry_point = state["entry_point"]
        index._max_level = int(state["max_level"])
        return index
