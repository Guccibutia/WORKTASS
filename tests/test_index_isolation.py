"""Два настоящих хранилища Chroma; численные векторы создаёт тест, не модель."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
from document_index import DocumentIndex, IndexSyncError
from chromadb import PersistentClient
from chromadb.config import Settings
from test_document_lifecycle import DeterministicFixtureEncoder


class IndexIsolation(unittest.TestCase):
    def test_legacy_4096_survives_failed_and_successful_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            materials = data / "materials"
            materials.mkdir(parents=True)
            legacy_dir = data / ".index"
            legacy = PersistentClient(path=str(legacy_dir), settings=Settings(anonymized_telemetry=False))
            old = legacy.create_collection("materials_test_legacy", embedding_function=None,
                                           metadata={"hnsw:space": "cosine"})
            old_values = [1.0] + [0.0] * 4095
            old.add(ids=["old-leaf"], embeddings=[old_values], documents=["Old example only."])
            (materials / "Dataset.txt").write_text("The modern example covers tensors.", encoding="utf-8")
            enc = DeterministicFixtureEncoder()
            current_dir = data / ".index-e5" / "v1"
            db = DocumentIndex(materials, current_dir, encoder=enc)

            def legacy_intact():
                rows = old.get(ids=["old-leaf"], include=["documents", "embeddings"])
                self.assertEqual(list(rows["embeddings"][0]), old_values)
                self.assertEqual(rows["documents"], ["Old example only."])
                self.assertEqual(len(legacy.list_collections()), 1)

            enc.invalid_size = True
            with self.assertRaises(IndexSyncError):
                db.sync()
            self.assertFalse((current_dir / "active.json").exists())
            legacy_intact()
            enc.invalid_size = False
            db.sync()
            generation = json.loads((current_dir / "active.json").read_text(encoding="utf-8"))["generation"]
            self.assertNotEqual(generation, old.name)
            new = PersistentClient(path=str(current_dir / "chroma-e5-v1"),
                                   settings=Settings(anonymized_telemetry=False))
            collection = new.get_collection(generation, embedding_function=None)
            rows = collection.get(include=["embeddings", "documents"])
            self.assertEqual(len(rows["embeddings"][0]), 384)
            self.assertEqual(rows["documents"], ["The modern example covers tensors."])
            self.assertEqual(collection.metadata["model_id"], enc.model_id)
            self.assertEqual(db.query("tensors")[0]["title"], "Dataset.txt")
            legacy_intact()

    def test_model_revision_is_part_of_index_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            materials = root / "materials"
            materials.mkdir()
            (materials / "Chapter.txt").write_text("Climatology studies climate.", encoding="utf-8")
            one = DeterministicFixtureEncoder()
            db = DocumentIndex(materials, root / "index", encoder=one)
            db.sync()
            original = db.status()["generation"]
            another = DeterministicFixtureEncoder()
            another.model_id = "fixture-only/term-vector-v2"
            changed = DocumentIndex(materials, root / "index", encoder=another)
            self.assertTrue(changed.status()["dirty"])
            changed.sync()
            self.assertNotEqual(changed.status()["generation"], original)
            self.assertGreater(another.passage_calls, 0)
            previous = json.loads((root / "index" / "previous.json").read_text(encoding="utf-8"))
            self.assertEqual(previous["generation"], original)
            self.assertEqual(previous["model_id"], one.model_id)


if __name__ == "__main__":
    unittest.main()
