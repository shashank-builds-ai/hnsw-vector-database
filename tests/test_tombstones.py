import tempfile
import unittest
from pathlib import Path

from hnsw_vector_db import HNSWIndex, VectorDatabase, clustered_vectors


def build_index(n=300, dim=16):
    index = HNSWIndex(dim=dim, ef_construction=60)
    vectors = clustered_vectors(n, dim, clusters=10, seed=11)
    for i, v in enumerate(vectors):
        index.insert(str(i), v)
    return index, vectors


class TestSoftDeleteIndex(unittest.TestCase):
    def test_soft_deleted_hidden_from_len_contains_search(self):
        index, vectors = build_index()
        index.soft_delete("0")
        self.assertEqual(len(index), 299)
        self.assertNotIn("0", index)
        self.assertTrue(index.is_deleted("0"))
        self.assertEqual(index.tombstone_count, 1)
        self.assertEqual(index.deleted_ids(), ["0"])
        self.assertNotIn("0", [rid for rid, _ in index.search(vectors[0], k=10)])
        with self.assertRaises(KeyError):
            index.vector_of("0")

    def test_top_k_filled_despite_many_tombstones(self):
        # Tombstone the 40 nearest neighbours; search must widen its
        # beam and still return a full top-10 of live results.
        index, vectors = build_index()
        nearest = [rid for rid, _ in index.search(vectors[0], k=40)]
        for rid in nearest:
            index.soft_delete(rid)
        results = index.search(vectors[0], k=10)
        self.assertEqual(len(results), 10)
        self.assertTrue(all(rid not in nearest for rid, _ in results))
        distances = [d for _, d in results]
        self.assertEqual(distances, sorted(distances))

    def test_restore_brings_node_back(self):
        index, vectors = build_index(n=100)
        index.soft_delete("0")
        index.restore("0")
        self.assertEqual(len(index), 100)
        self.assertIn("0", index)
        self.assertFalse(index.is_deleted("0"))
        self.assertEqual(index.search(vectors[0], k=1)[0][0], "0")

    def test_soft_delete_and_restore_errors(self):
        index, _ = build_index(n=20)
        with self.assertRaises(KeyError):
            index.soft_delete("missing")
        index.soft_delete("1")
        with self.assertRaises(KeyError):
            index.soft_delete("1")  # already tombstoned
        with self.assertRaises(KeyError):
            index.restore("2")  # live, not deleted
        with self.assertRaises(KeyError):
            index.restore("missing")
        with self.assertRaises(KeyError):
            index.insert("1", [0.1] * 16)  # id still reserved by tombstone

    def test_update_revives_and_hard_delete_removes_tombstone(self):
        index, vectors = build_index(n=50)
        index.soft_delete("0")
        index.update("0", vectors[1])
        self.assertIn("0", index)
        self.assertEqual(index.tombstone_count, 0)
        index.soft_delete("0")
        index.delete("0")  # hard delete works on a tombstone
        self.assertEqual(index.tombstone_count, 0)
        self.assertEqual(len(index), 49)
        index.insert("0", vectors[0])  # id is free again
        self.assertIn("0", index)

    def test_compact_drops_tombstones_and_keeps_search_working(self):
        index, vectors = build_index()
        for i in range(0, 300, 3):
            index.soft_delete(str(i))
        self.assertEqual(index.tombstone_count, 100)
        self.assertEqual(index.compact(), 100)
        self.assertEqual(index.tombstone_count, 0)
        self.assertEqual(len(index), 200)
        self.assertEqual(index.stats()["total_nodes"], 200)
        results = index.search(vectors[1], k=10)
        self.assertEqual(len(results), 10)
        self.assertTrue(all(int(rid) % 3 != 0 for rid, _ in results))
        self.assertEqual(index.compact(), 0)  # no-op when clean

    def test_all_soft_deleted_searches_empty_then_compacts_empty(self):
        index, vectors = build_index(n=30)
        for i in range(30):
            index.soft_delete(str(i))
        self.assertEqual(len(index), 0)
        self.assertEqual(index.search(vectors[0], k=5), [])
        self.assertEqual(index.compact(), 30)
        self.assertEqual(index.search(vectors[0], k=5), [])
        index.insert("new", vectors[0])  # usable again after emptying
        self.assertEqual(index.search(vectors[0], k=1)[0][0], "new")

    def test_stats_report_tombstones(self):
        index, _ = build_index(n=100)
        index.soft_delete("0")
        index.soft_delete("1")
        stats = index.stats()
        self.assertEqual(stats["size"], 98)
        self.assertEqual(stats["tombstones"], 2)
        self.assertEqual(stats["total_nodes"], 100)
        self.assertEqual(stats["nodes_per_layer"][0], 98)


class TestSoftDeleteDatabase(unittest.TestCase):
    def build_db(self, n=200, dim=16):
        db = VectorDatabase(dim=dim)
        vectors = clustered_vectors(n, dim, clusters=10, seed=5)
        for i, v in enumerate(vectors):
            db.insert(f"doc-{i}", v, {"topic": ["ai", "ml"][i % 2]})
        return db, vectors

    def test_database_soft_delete_restore_and_filtered_search(self):
        db, vectors = self.build_db()
        db.soft_delete("doc-0")
        self.assertEqual(len(db), 199)
        self.assertNotIn("doc-0", db)
        self.assertIsNone(db.get("doc-0"))
        self.assertTrue(db.is_deleted("doc-0"))
        # Filtered search (incl. the exact-scan fallback) skips tombstones.
        results = db.search(vectors[0], k=10, filter={"topic": "ai"})
        self.assertNotIn("doc-0", [r.id for r in results])
        db.restore("doc-0")
        self.assertEqual(db.get("doc-0")[1], {"topic": "ai"})  # metadata kept
        self.assertEqual(db.search(vectors[0], k=1)[0].id, "doc-0")

    def test_database_compact_and_upsert_revive(self):
        db, vectors = self.build_db(n=100)
        db.soft_delete("doc-0")
        db.upsert("doc-0", vectors[2], {"topic": "revived"})
        self.assertIn("doc-0", db)
        self.assertEqual(db.get("doc-0")[1], {"topic": "revived"})
        db.soft_delete("doc-1")
        db.soft_delete("doc-2")
        self.assertEqual(db.compact(), 2)
        self.assertEqual(db.tombstone_count, 0)
        self.assertIsNone(db.get("doc-1"))
        with self.assertRaises(KeyError):
            db.restore("doc-1")  # metadata and node are gone for good

    def test_tombstones_survive_save_load(self):
        db, vectors = self.build_db(n=100)
        db.soft_delete("doc-0")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "db.json"
            db.save(path)
            restored = VectorDatabase.load(path)
        self.assertEqual(len(restored), 99)
        self.assertTrue(restored.is_deleted("doc-0"))
        self.assertNotIn("doc-0", [r.id for r in restored.search(vectors[0], k=10)])
        restored.restore("doc-0")
        self.assertEqual(restored.search(vectors[0], k=1)[0].id, "doc-0")


if __name__ == "__main__":
    unittest.main()
