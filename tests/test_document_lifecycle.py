"""Жизненный цикл проверяется на реальном хранилище, тестовом кодировщике и созданных на месте файлах.

Тестовый кодировщик ниже не является моделью E5. Страницы PDF, векторы и изменения
на диске настоящие; качества семантического поиска и работы Ollama тест не измеряет.
"""
import hashlib
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
from document_index import DocumentIndex, IndexSyncError


class DeterministicFixtureEncoder:
    model_id = "fixture-only/term-vector-v1"
    dimension = 384

    def __init__(self):
        self.passage_calls = 0
        self.fail = False
        self.invalid_size = False

    def _vec(self, text):
        v = [0.0] * self.dimension
        for word in re.findall(r"\w+", text.lower()):
            bucket = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % self.dimension
            v[bucket] += 1
        size = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / size for x in v]

    def embed_passages(self, texts):
        self.passage_calls += 1
        if self.fail:
            raise RuntimeError("Учебный пример недоступного кодировщика")
        return [[0.0] * 4096 for _ in texts] if self.invalid_size else [self._vec(v) for v in texts]

    def embed_queries(self, texts):
        return [self._vec(v) for v in texts]

    def status(self):
        return {"ready": not self.fail, "message": "Тестовый кодировщик"}


def pdf_pages(texts):
    """Минимальный текстовый PDF из ASCII-строк, без внешнего файла и зависимости."""
    items = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        ("<< /Type /Pages /Kids [" + " ".join(f"{4 + 2*i} 0 R" for i in range(len(texts)))
         + f"] /Count {len(texts)} >>").encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, t in enumerate(texts):
        items.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                      f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5+2*i} 0 R >>").encode())
        stream = ("BT /F1 12 Tf 40 732 Td (" + t + ") Tj ET").encode("ascii")
        items.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, item in enumerate(items, 1):
        offsets.append(len(output))
        output.extend(f"{i} 0 obj\n".encode() + item + b"\nendobj\n")
    start = len(output)
    output.extend(f"xref\n0 {len(items)+1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(f"trailer << /Size {len(items)+1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return bytes(output)


class DocumentLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        home = Path(self.tmp.name)
        self.materials = home / "Учебные материалы"
        self.materials.mkdir()
        self.store = home / "indexes"
        self.encoder = DeterministicFixtureEncoder()
        self.db = DocumentIndex(self.materials, self.store, encoder=self.encoder)

    def test_change_with_identical_size_and_timestamp(self):
        f = self.materials / "Лекция.txt"
        before = b"Signal colour is amber. The lecture discusses amber."
        f.write_bytes(before)
        self.db.sync()
        first = self.db.status()
        times = f.stat()
        after = before.replace(b"amber", b"green")
        self.assertEqual(len(before), len(after))
        f.write_bytes(after)
        os.utime(f, ns=(times.st_atime_ns, times.st_mtime_ns))
        self.db.sync()
        now = self.db.status()
        self.assertNotEqual(first["generation"], now["generation"])
        self.assertEqual(next(d["sha256"] for d in now["documents"] if d["name"] == f.name),
                         hashlib.sha256(after).hexdigest())
        rows = self.db.query("green colour")
        self.assertTrue(any("green" in r["text"] for r in rows))
        self.assertFalse(any("amber" in r["text"] for r in rows))

    def test_duplicate_content_and_surviving_alias(self):
        text = b"Algebra describes vectors in a space of coordinates."
        first = self.materials / "Алгебра.txt"
        alias = self.materials / "Повтор.txt"
        first.write_bytes(text)
        self.db.sync()
        count = self.db.status()["chunk_count"]
        alias.write_bytes(text)
        self.db.sync()
        self.assertEqual(self.db.status()["chunk_count"], count)
        first.unlink()
        self.db.sync()
        hits = self.db.query("algebra vectors")
        self.assertTrue(hits)
        self.assertEqual({h["title"] for h in hits}, {alias.name})
        self.assertEqual(self.db.status()["chunk_count"], count)

    def test_pdf_pages_and_metadata_after_restart(self):
        f = self.materials / "Вектор и граф.pdf"
        f.write_bytes(pdf_pages(["The heliotrope chapter concerns numbers.",
                                 "The mycelium chapter explains mycelium."]))
        self.db.sync()
        self.assertEqual(self.db.status()["dimension"], 384)
        reopened = DocumentIndex(self.materials, self.store, encoder=self.encoder)
        hits = reopened.query("mycelium chapter explains")
        self.assertTrue(hits)
        self.assertEqual((hits[0]["title"], hits[0]["page"]), (f.name, 2))
        self.assertIn("mycelium", hits[0]["text"].lower())
        self.assertTrue(hits[0]["doc"])
        self.assertEqual(f.read_bytes(), pdf_pages(["The heliotrope chapter concerns numbers.",
                                                  "The mycelium chapter explains mycelium."]))

    def test_add_and_delete_also_removes_chunks(self):
        self.db.add("Памятка.txt", b"Biology explains photosynthesis in plants.")
        self.db.sync()
        self.assertGreater(self.db.status()["chunk_count"], 0)
        self.assertTrue(self.db.query("photosynthesis"))
        self.db.remove("Памятка.txt")
        self.db.sync()
        self.assertEqual(self.db.status()["chunk_count"], 0)
        self.assertEqual(self.db.query("photosynthesis"), [])

    def test_noop_and_manual_reindex(self):
        (self.materials / "Курс.txt").write_text("Learning paths and graph prerequisites.", encoding="utf-8")
        self.db.sync()
        normal = self.db.status()
        calls = self.encoder.passage_calls
        self.db.sync()
        self.assertEqual(self.db.status()["generation"], normal["generation"])
        self.assertEqual(calls, self.encoder.passage_calls)
        self.db.sync(force=True)
        self.assertNotEqual(self.db.status()["generation"], normal["generation"])
        self.assertGreater(self.encoder.passage_calls, calls)

    def test_validation_failure_keeps_last_generation(self):
        f = self.materials / "Курс.txt"
        f.write_text("Old approved snapshot with simple derivatives.", encoding="utf-8")
        self.db.sync()
        generation = self.db.status()["generation"]
        f.write_text("Updated course covers integrals rather than derivatives.", encoding="utf-8")
        for mode in ("invalid_size", "fail"):
            with self.subTest(mode=mode):
                setattr(self.encoder, mode, True)
                with self.assertRaises(IndexSyncError):
                    self.db.sync(force=True)
                self.assertEqual(self.db.status()["generation"], generation)
                try:
                    stale = self.db.query("old approved snapshot")
                except (IndexSyncError, ValueError):
                    stale = []
                self.assertFalse(any("Old approved" in r["text"] for r in stale))
                setattr(self.encoder, mode, False)
        self.db.sync()
        self.assertNotEqual(self.db.status()["generation"], generation)
        self.assertTrue(any("integrals" in row["text"] for row in self.db.query("integrals")))

    def test_empty_collection_and_blank_upload(self):
        self.db.sync()
        self.assertEqual(self.db.query("Что такое граф?"), [])
        (self.materials / "Пустая лекция.txt").write_bytes(b" \n\t")
        try:
            self.db.sync()
        except IndexSyncError:
            pass
        self.assertEqual(self.db.status()["chunk_count"], 0)
        self.assertEqual(self.db.status()["dimension"], 384)


if __name__ == "__main__":
    unittest.main()
