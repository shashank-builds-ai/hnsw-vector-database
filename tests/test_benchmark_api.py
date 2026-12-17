import unittest

from hnsw_vector_db import run_benchmark
from hnsw_vector_db.benchmark import clustered_vectors


class TestBenchmark(unittest.TestCase):
    def test_clustered_vectors_shape_and_seed(self):
        a = clustered_vectors(50, 8, seed=1)
        b = clustered_vectors(50, 8, seed=1)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 50)
        self.assertTrue(all(len(v) == 8 for v in a))

    def test_small_benchmark_recall(self):
        result = run_benchmark(n=1000, dim=32, queries=50, k=10)
        self.assertGreaterEqual(result.recall_at_k, 0.9)
        self.assertGreater(result.hnsw_mean_ms, 0)
        self.assertGreater(result.build_seconds, 0)
        self.assertIn("| 1,000 |", result.as_row())


try:
    from fastapi.testclient import TestClient

    from hnsw_vector_db.api import app

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed")
class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.dim = cls.client.get("/health").json()["dim"]

    def test_health_and_stats(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")
        self.assertIn("nodes_per_layer", self.client.get("/stats").json())

    def test_upsert_search_delete_flow(self):
        vector = [1.0] + [0.0] * (self.dim - 1)
        other = [0.0, 1.0] + [0.0] * (self.dim - 2)
        r = self.client.post("/vectors", json={"id": "api-a", "vector": vector,
                                               "metadata": {"topic": "ai"}})
        self.assertEqual(r.status_code, 201)
        self.client.post("/vectors", json={"id": "api-b", "vector": other,
                                           "metadata": {"topic": "data"}})
        results = self.client.post("/search", json={"vector": vector, "k": 1}).json()
        self.assertEqual(results["results"][0]["id"], "api-a")
        filtered = self.client.post(
            "/search", json={"vector": vector, "k": 5, "filter": {"topic": "data"}}
        ).json()
        self.assertEqual([x["id"] for x in filtered["results"]], ["api-b"])
        self.assertEqual(self.client.get("/vectors/api-a").status_code, 200)
        self.assertEqual(self.client.delete("/vectors/api-a").status_code, 200)
        self.assertEqual(self.client.get("/vectors/api-a").status_code, 404)
        self.client.delete("/vectors/api-b")

    def test_wrong_dimension_422(self):
        r = self.client.post("/vectors", json={"id": "bad", "vector": [1.0, 2.0]})
        self.assertEqual(r.status_code, 422)

    def test_delete_missing_404(self):
        self.assertEqual(self.client.delete("/vectors/ghost").status_code, 404)


if __name__ == "__main__":
    unittest.main()
