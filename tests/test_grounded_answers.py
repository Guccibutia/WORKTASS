"""Проверки доступности и источников на одном открытом синтетическом PDF.

Кодировщик тестовый; ответы Ollama для проверки формата имитируются явно.
"""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import rag
from document_index import DocumentIndex
from test_document_lifecycle import DeterministicFixtureEncoder, pdf_pages


class GroundedAnswers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        materials = home / "materials"
        materials.mkdir()
        (materials / "Образец.pdf").write_bytes(pdf_pages(["Limestone is a sedimentary rock.",
                                                            "Photosynthesis uses light energy."]))
        (materials / "Образец.url").write_text("https://example.org/course.pdf", encoding="utf-8")
        index = DocumentIndex(materials, home / "index", DeterministicFixtureEncoder())
        p = patch.object(rag, "library", return_value=index)
        p.start()
        self.addCleanup(p.stop)
        self.question = "Photosynthesis uses light energy?"

    def assert_source(self, result):
        self.assertTrue(result["sources"])
        first = result["sources"][0]
        self.assertEqual((first["title"], first["page"], first["url"]),
                         ("Образец.pdf", 2, "https://example.org/course.pdf"))
        self.assertIn("Photosynthesis uses light energy.", result["answer"])
        ids = {x["id"] for x in result["sources"]}
        self.assertEqual(set(re.findall(r"\[([^\]]+)\]", result["answer"])), ids)

    def test_explicit_qwen_off_never_calls_ollama(self):
        with patch.object(rag, "LOCAL_MODEL_ENABLED", False), patch.object(rag, "_read_local") as http:
            result = rag.answer_materials(self.question)
        http.assert_not_called()
        self.assertEqual(result["mode"], "extractive")
        self.assert_source(result)

    def test_stopped_ollama_still_returns_extract(self):
        with patch.object(rag, "LOCAL_MODEL_ENABLED", True), patch.object(
            rag, "ollama_model_available", side_effect=ConnectionRefusedError("No loopback service")
        ):
            result = rag.answer_materials(self.question)
        self.assertEqual(result["mode"], "extractive")
        self.assert_source(result)

    def test_untrusted_foreign_citations_discarded(self):
        for payload in [
            {"n": 99}, {"n": True}, {"n": "1"}, {"n": 1, "sources": ["foreign"]},
            {"answer": "Source says 991 years [foreign]"}, {"n": "https://example.org/unrelated"},
        ]:
            with self.subTest(payload=payload), patch.object(rag, "LOCAL_MODEL_ENABLED", True), patch.object(
                rag, "ollama_model_available", return_value=True
            ), patch.object(rag, "_read_local", return_value={"response": json.dumps(payload)}):
                result = rag.answer_materials(self.question)
                self.assertEqual(result["mode"], "extractive")
                self.assertNotIn("foreign", result["answer"])
                self.assertNotIn("991", result["answer"])
                self.assertNotIn("unrelated", result["answer"])
                self.assert_source(result)
        # Корректный выбор даёт текст дословно из PDF, а не произвольное объяснение.
        with patch.object(rag, "LOCAL_MODEL_ENABLED", True), patch.object(
            rag, "ollama_model_available", return_value=True
        ), patch.object(rag, "_read_local", return_value={"response": '{"n": 1}'}):
            selected = rag.answer_materials(self.question)
        self.assertEqual(selected["mode"], "qwen")
        self.assertEqual(selected["answer"], "Photosynthesis uses light energy. [1]")
        self.assert_source(selected)

    def test_empty_and_offtopic_do_not_assert_a_fact(self):
        for question in ["", " ", "Астрономическая нейтронная звезда Бетельгейзе?",
                         "Какова стоимость лицензии Ollama для НИТУ МИСИС в рублях?"]:
            with self.subTest(question=question), patch.object(rag, "LOCAL_MODEL_ENABLED", False):
                result = rag.answer_materials(question)
                self.assertEqual(result["sources"], [])
                self.assertEqual(result["mode"], "empty")

        # Даже очень высокий косинусный балл сам по себе не подтверждает сумму в рублях.
        irrelevant = {"title": "Введение в Ollama и МИСИС.pdf", "text": "Ollama используется для запуска моделей.",
                      "score": .99, "doc": "synthetic-only", "page": 2, "url": "", "id": "1"}
        self.assertFalse(rag._relevant("Какова стоимость лицензии Ollama для НИТУ МИСИС в рублях?", [irrelevant]))


if __name__ == "__main__":
    unittest.main()
