import json
import tempfile
import unittest
from pathlib import Path

from hnsw_vector_db import VectorDatabase, clustered_vectors


def build_db(n=400, dim=16):
    db = VectorDatabase(dim=dim)
    vectors = clustered_vectors(n, dim, clusters=10, seed=5)
    for i, v in enumerate(vectors):
        db.insert(f"doc-{i}", v, {"topic": ["ai", "data", "ml"][i % 3],
                                  "year": 2022 + i % 5, "score": i % 7})
    return db, vectors


class TestDatabase(unittest.TestCase):
    def test_insert_get_len(self):
        db, vectors = build_db(n=50)
        self.assertEqual(len(db), 50)
        vector, metadata = db.get("doc-3")
        self.assertEqual(vector, vectors[3])
        self.assertEqual(metadata["topic"], "ai")
        self.assertIsNone(db.get("missing"))

    def test_upsert_replaces(self):
        db, vectors = build_db(n=50)
        db.upsert("doc-0", vectors[1], {"topic": "new"})
        self.assertEqual(len(db), 50)
        self.assertEqual(db.get("doc-0")[1], {"topic": "new"})
        db.upsert("doc-new", vectors[1], {})
        self.assertEqual(len(db), 51)

    def test_update_metadata_only(self):
        db, _ = build_db(n=50)
        db.update("doc-0", metadata={"topic": "changed"})
        self.assertEqual(db.get("doc-0")[1]["topic"], "changed")

    def test_update_missing_raises(self):
        db, _ = build_db(n=10)
        with self.assertRaises(KeyError):
            db.update("nope", metadata={})

    def test_delete(self):
        db, vectors = build_db(n=100)
        db.delete("doc-0")
        self.assertNotIn("doc-0", db)
        self.assertNotIn("doc-0", [r.id for r in db.search(vectors[0], k=10)])

    def test_search_returns_metadata(self):
        db, vectors = build_db()
        result = db.search(vectors[0], k=1)[0]
        self.assertEqual(result.id, "doc-0")
        self.assertIn("topic", result.metadata)


class TestFilters(unittest.TestCase):
    def test_equality_filter(self):
        db, vectors = build_db()
        results = db.search(vectors[0], k=5, filter={"topic": "ml"})
        self.assertEqual(len(results), 5)
        self.assertTrue(all(r.metadata["topic"] == "ml" for r in results))

    def test_range_filter(self):
        db, vectors = build_db()
        results = db.search(vectors[0], k=5, filter={"year": {"$gte": 2025}})
        self.assertTrue(all(r.metadata["year"] >= 2025 for r in results))

    def test_in_filter(self):
        db, vectors = build_db()
        results = db.search(vectors[0], k=5, filter={"topic": {"$in": ["ai", "ml"]}})
        self.assertTrue(all(r.metadata["topic"] in {"ai", "ml"} for r in results))

    def test_combined_filter(self):
        db, vectors = build_db()
        results = db.search(vectors[0], k=5,
                            filter={"topic": "data", "score": {"$lt": 3}})
        self.assertTrue(all(r.metadata["topic"] == "data" and r.metadata["score"] < 3
                            for r in results))

    def test_selective_filter_still_finds_matches(self):
        db, vectors = build_db(n=400)
        db.update("doc-399", metadata={"topic": "rare", "year": 2026, "score": 1})
        results = db.search(vectors[0], k=3, filter={"topic": "rare"})
        self.assertEqual([r.id for r in results], ["doc-399"])

    def test_filter_no_matches(self):
        db, vectors = build_db(n=100)
        self.assertEqual(db.search(vectors[0], k=5, filter={"topic": "nope"}), [])

    def test_unknown_operator_raises(self):
        db, vectors = build_db(n=20)
        with self.assertRaises(ValueError):
            db.search(vectors[0], k=5, filter={"year": {"$between": [1, 2]}})


class TestPersistence(unittest.TestCase):
    def test_round_trip_preserves_results(self):
        db, vectors = build_db()
        before = [(r.id, round(r.distance, 9)) for r in db.search(vectors[7], k=10)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "db.json"
            db.save(path)
            restored = VectorDatabase.load(path)
        after = [(r.id, round(r.distance, 9)) for r in restored.search(vectors[7], k=10)]
        self.assertEqual(before, after)
        self.assertEqual(len(restored), len(db))
        self.assertEqual(restored.get("doc-3"), db.get("doc-3"))
        self.assertEqual(restored.stats()["nodes_per_layer"],
                         db.stats()["nodes_per_layer"])

    def test_loaded_db_accepts_inserts(self):
        db, vectors = build_db(n=100)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "db.json"
            db.save(path)
            restored = VectorDatabase.load(path)
        restored.insert("doc-new", vectors[0], {"topic": "ai"})
        self.assertEqual(len(restored), 101)
        self.assertIn("doc-new", [r.id for r in restored.search(vectors[0], k=3)])

    def test_bad_format_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "db.json"
            path.write_text(json.dumps({"format_version": 99}))
            with self.assertRaises(ValueError):
                VectorDatabase.load(path)


if __name__ == "__main__":
    unittest.main()
