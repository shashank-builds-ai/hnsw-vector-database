import unittest

from hnsw_vector_db import ExactIndex, HNSWIndex, clustered_vectors
from hnsw_vector_db.distance import cosine_distance, distance, normalize


def build(n=600, dim=32, **kwargs):
    kwargs.setdefault("ef_construction", 60)
    index = HNSWIndex(dim=dim, **kwargs)
    vectors = clustered_vectors(n, dim, clusters=20, seed=3)
    for i, v in enumerate(vectors):
        index.insert(str(i), v)
    return index, vectors


class TestDistance(unittest.TestCase):
    def test_cosine_identical_is_zero(self):
        self.assertAlmostEqual(cosine_distance((1.0, 2.0), (2.0, 4.0)), 0.0)

    def test_cosine_opposite_is_two(self):
        self.assertAlmostEqual(cosine_distance((1.0, 0.0), (-1.0, 0.0)), 2.0)

    def test_euclidean(self):
        self.assertAlmostEqual(distance("euclidean", (0.0, 0.0), (3.0, 4.0)), 5.0)

    def test_dot_negated(self):
        self.assertAlmostEqual(distance("dot", (1.0, 2.0), (3.0, 4.0)), -11.0)

    def test_unknown_metric(self):
        with self.assertRaises(ValueError):
            distance("manhattan", (1.0,), (2.0,))

    def test_normalize_zero_raises(self):
        with self.assertRaises(ValueError):
            normalize((0.0, 0.0))


class TestIndexBasics(unittest.TestCase):
    def test_empty_search(self):
        self.assertEqual(HNSWIndex(dim=4).search([1, 0, 0, 0]), [])

    def test_single_vector(self):
        index = HNSWIndex(dim=2)
        index.insert("a", [1.0, 0.0])
        self.assertEqual(index.search([1.0, 0.0], k=5), [("a", 0.0)])

    def test_duplicate_insert_raises(self):
        index = HNSWIndex(dim=2)
        index.insert("a", [1.0, 0.0])
        with self.assertRaises(KeyError):
            index.insert("a", [0.0, 1.0])

    def test_dimension_mismatch(self):
        index = HNSWIndex(dim=3)
        with self.assertRaises(ValueError):
            index.insert("a", [1.0, 0.0])
        index.insert("a", [1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            index.search([1.0, 0.0])

    def test_non_finite_rejected(self):
        with self.assertRaises(ValueError):
            HNSWIndex(dim=2).insert("a", [float("inf"), 0.0])

    def test_invalid_params(self):
        for kwargs in ({"dim": 0}, {"dim": 2, "m": 1}, {"dim": 2, "metric": "x"},
                       {"dim": 2, "ef_search": 0}):
            with self.assertRaises(ValueError):
                HNSWIndex(**kwargs)

    def test_k_must_be_positive(self):
        index, vectors = build(n=50)
        with self.assertRaises(ValueError):
            index.search(vectors[0], k=0)

    def test_results_sorted_by_distance(self):
        index, vectors = build()
        results = index.search(vectors[0], k=10)
        distances = [d for _, d in results]
        self.assertEqual(distances, sorted(distances))
        self.assertEqual(results[0][0], "0")  # itself is closest

    def test_k_larger_than_size(self):
        index, vectors = build(n=20)
        self.assertLessEqual(len(index.search(vectors[0], k=100)), 20)


class TestRecall(unittest.TestCase):
    def test_recall_vs_exact(self):
        index, vectors = build(n=2000, dim=32)
        exact = ExactIndex(dim=32)
        for i, v in enumerate(vectors):
            exact.insert(str(i), v)
        recalls = []
        for query in vectors[::100]:
            truth = {rid for rid, _ in exact.search(query, k=10)}
            found = {rid for rid, _ in index.search(query, k=10)}
            recalls.append(len(truth & found) / 10)
        self.assertGreaterEqual(sum(recalls) / len(recalls), 0.9)

    def test_higher_ef_search_not_worse(self):
        index, vectors = build(n=1500, dim=32)
        exact = ExactIndex(dim=32)
        for i, v in enumerate(vectors):
            exact.insert(str(i), v)

        def recall(ef):
            vals = []
            for query in vectors[::75]:
                truth = {r for r, _ in exact.search(query, k=10)}
                found = {r for r, _ in index.search(query, k=10, ef_search=ef)}
                vals.append(len(truth & found) / 10)
            return sum(vals) / len(vals)

        self.assertGreaterEqual(recall(200), recall(10) - 0.05)

    def test_euclidean_metric(self):
        index, vectors = build(n=300, dim=16, metric="euclidean")
        self.assertEqual(index.search(vectors[5], k=1)[0][0], "5")

    def test_deterministic_with_seed(self):
        a, _ = build(n=300)
        b, _ = build(n=300)
        self.assertEqual(a.stats()["nodes_per_layer"], b.stats()["nodes_per_layer"])
        self.assertEqual(a.entry_point, b.entry_point)


class TestGraphStructure(unittest.TestCase):
    def test_degree_bounded(self):
        index, _ = build(n=800, m=8)
        for node_id in list(index._nodes):
            self.assertLessEqual(index.degree(node_id, 0), 16)
            for layer in range(1, index.level_of(node_id) + 1):
                self.assertLessEqual(index.degree(node_id, layer), 8)

    def test_layers_shrink(self):
        index, _ = build(n=2000)
        per_layer = index.stats()["nodes_per_layer"]
        self.assertEqual(per_layer[0], 2000)
        self.assertTrue(all(a >= b for a, b in zip(per_layer, per_layer[1:])))
        self.assertGreater(index.max_level, 0)

    def test_edges_symmetric(self):
        index, _ = build(n=400)
        for node_id, node in index._nodes.items():
            for layer, neighbours in enumerate(node.neighbours):
                for neighbour in neighbours:
                    self.assertIn(node_id, index._nodes[neighbour].neighbours[layer])


class TestDeleteUpdate(unittest.TestCase):
    def test_delete_removes_from_results(self):
        index, vectors = build(n=300)
        index.delete("0")
        self.assertNotIn("0", index)
        self.assertNotIn("0", [rid for rid, _ in index.search(vectors[0], k=10)])

    def test_delete_missing_raises(self):
        with self.assertRaises(KeyError):
            HNSWIndex(dim=2).delete("nope")

    def test_delete_entry_point(self):
        index, vectors = build(n=300)
        index.delete(index.entry_point)
        self.assertIsNotNone(index.entry_point)
        self.assertEqual(len(index.search(vectors[1], k=5)), 5)

    def test_delete_all_then_reinsert(self):
        index = HNSWIndex(dim=2)
        index.insert("a", [1.0, 0.0])
        index.delete("a")
        self.assertEqual(len(index), 0)
        self.assertEqual(index.search([1.0, 0.0]), [])
        index.insert("b", [0.0, 1.0])
        self.assertEqual(index.search([0.0, 1.0], k=1)[0][0], "b")

    def test_update_moves_vector(self):
        index = HNSWIndex(dim=2, metric="euclidean")
        index.insert("a", [0.0, 0.0])
        index.insert("b", [10.0, 10.0])
        index.update("a", [9.0, 9.0])
        self.assertEqual(index.search([10.0, 10.0], k=1)[0][0], "b")
        self.assertEqual(index.search([9.0, 9.0], k=1)[0][0], "a")
        self.assertEqual(len(index), 2)

    def test_update_missing_raises(self):
        with self.assertRaises(KeyError):
            HNSWIndex(dim=2).update("nope", [1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
