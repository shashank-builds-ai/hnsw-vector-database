"""Distance metrics, implemented with the standard library only.

All metrics return a *distance* where smaller means closer, so the index
code never has to care which metric is in use:

- ``cosine``: ``1 - cosine_similarity`` in ``[0, 2]``.
- ``euclidean``: straight-line L2 distance.
- ``dot``: negated inner product (maximising similarity minimises distance).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Vector = tuple[float, ...]

METRICS = ("cosine", "euclidean", "dot")


def validate_vector(vector: Sequence[float], dim: int | None = None) -> Vector:
    """Coerce ``vector`` to a tuple of finite floats, checking dimension."""
    try:
        values = tuple(float(v) for v in vector)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"vector must be a sequence of numbers: {exc}") from exc
    if not values:
        raise ValueError("vector must not be empty")
    if dim is not None and len(values) != dim:
        raise ValueError(f"expected dimension {dim}, got {len(values)}")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("vector values must be finite")
    return values


def norm(vector: Vector) -> float:
    return math.sqrt(sum(v * v for v in vector))


def normalize(vector: Vector) -> Vector:
    n = norm(vector)
    if n == 0.0:
        raise ValueError("cannot normalize a zero vector")
    return tuple(v / n for v in vector)


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def cosine_distance(a: Vector, b: Vector) -> float:
    denom = norm(a) * norm(b)
    if denom == 0.0:
        raise ValueError("cosine distance is undefined for a zero vector")
    similarity = max(-1.0, min(1.0, dot(a, b) / denom))
    return 1.0 - similarity


def euclidean_distance(a: Vector, b: Vector) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


def negative_dot(a: Vector, b: Vector) -> float:
    return -dot(a, b)


_DISTANCE_FUNCS = {
    "cosine": cosine_distance,
    "euclidean": euclidean_distance,
    "dot": negative_dot,
}


def distance(metric: str, a: Vector, b: Vector) -> float:
    try:
        func = _DISTANCE_FUNCS[metric]
    except KeyError:
        raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}") from None
    return func(a, b)
