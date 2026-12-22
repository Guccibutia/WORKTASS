"""Проверки учебного каталога на открытых данных. Запуск из корня: python -m unittest discover -s tests -v."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
from navigator import Navigator, load
from query import answer
from llm import validate_ollama_answer


class CatalogRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load()
        cls.nav = Navigator(cls.catalog)

    def test_catalog_file_identical_to_baseline(self):
        digest = hashlib.sha256((APP / "data" / "catalog.json").read_bytes()).hexdigest()
        self.assertEqual(digest, "e659413352f3694304017dfaeeb591252ff9c689b2f6bb77bdba1c736cbb1ced")

    def test_workload_and_edge_counts(self):
        self.assertEqual((len(self.nav.c), self.nav.dag.number_of_edges()), (30, 82))
        self.assertEqual(sum(len(x["external"]) for x in self.nav.c.values()), 4)
        self.assertEqual(Navigator(self.catalog, self.nav.c.keys()).credits(), 120)

    def test_route_and_record_book_are_independent(self):
        direct = {"5", "7", "10", "17"}
        self.assertEqual(set(self.nav.route("20")["direct"]), direct)
        self.assertEqual(set(self.nav.route("20")["indirect"]), {"15"})
        for done, expected_steps, credits in [((), 5, 0), (["7"], 4, 4), (direct | {"15"}, 0, 19)]:
            with self.subTest(done=done):
                scoped = Navigator(self.catalog, done)
                self.assertEqual(len(scoped.route("20")["missing"]), expected_steps)
                self.assertEqual(scoped.credits(), credits)
        self.assertEqual(self.nav.credits(), 0)

    def test_numeric_spelled_roman_workload(self):
        for question, hours in [
            ("Сколько часов на 1 курсе?", 2160), ("Сколько часов на первом курсе?", 2160),
            ("Сколько часов на I курсе?", 2160), ("Сколько часов во II семестре?", 1116),
            ("Сколько часов в третьем семестре?", 1080), ("Сколько часов в 4 семестре?", 1080),
            ("Сколько часов за всю программу?", 4320),
        ]:
            with self.subTest(question=question):
                text = answer(self.nav, question, [])["text"]
                self.assertIn(str(hours), "".join(text.split()))

    def test_direct_and_reversed_prerequisite(self):
        direct = answer(self.nav, "Перед машинным обучением нужно пройти базы данных?", [])["text"]
        reversed_ = answer(self.nav, "Перед базами данных нужно пройти машинное обучение?", [])["text"]
        self.assertIn("прямая", direct)
        self.assertIn("не найдено", reversed_)

    def test_citation_allowlist(self):
        for candidate in [
            {"answer": "Не из источника [99]", "sources": ["99"]},
            {"answer": "Расхождение [2]", "sources": ["1"]},
            {"answer": "Нет ссылки", "sources": ["1"]},
        ]:
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                validate_ollama_answer(json.dumps(candidate), {"1"})


if __name__ == "__main__":
    unittest.main()
