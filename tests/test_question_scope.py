"""Явный номер, рубрика и перечисленные вместе темы ограничивают выбор локальной модели."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
import rag


class QuestionScope(unittest.TestCase):
    def test_exact_lecture_number_and_adjacent_rows(self):
        scope=rag.requested_section("Какие темы включает лекция №8 о больших языковых моделях?")
        text=("Лекция 7 Ранняя тема. /Лек/ 3.2 Лекция 8 Большие языковые модели. Генерация. "
              "/Лек/ Практика 8 Другие подходы.")
        self.assertEqual(scope(text),"Лекция 8 Большие языковые модели. Генерация.")
        self.assertFalse(scope("Лекция 18 Большие языковые модели."))
        self.assertFalse(scope("Раздел 8 Большие языковые модели."))

    def test_course_goal_is_not_a_nearby_title(self):
        scope=rag.requested_section("В чём цель освоения дисциплины?")
        self.assertEqual(scope("ЦЕЛИ ОСВОЕНИЯ 1.1 Целью освоения курса является развитие навыков. 1.2 Далее."),
                         "Целью освоения курса является развитие навыков.")
        self.assertFalse(scope("Критерии оценивания курса и освоенные навыки."))

    def test_coordinated_concepts_both_present_same_row(self):
        scope=rag.requested_section("Где в рабочей программе описаны регрессия и случайный лес?")
        text=("Лекция 1 Регрессия для прогноза. /Лек/ Лекция 2 Деревья решений для регрессии. "
              "Случайный лес /Лек/ Практика 3 Линейные модели.")
        self.assertEqual(scope(text),"Лекция 2 Деревья решений для регрессии. Случайный лес")
        self.assertFalse(scope("Лекция 1 Регрессия. /Лек/ Лекция 2 Случайный лес. /Лек/"))
