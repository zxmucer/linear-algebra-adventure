import random
import unittest
from game import question
from game.question_templates import TEMPLATES
from demo import generate
from tools.audit_question_math import verify


class QuestionTests(unittest.TestCase):
    def test_coverage_and_answers(self):
        random.seed(2026)
        self.assertEqual(len({t.kp for t in TEMPLATES}), 20)
        self.assertEqual(len({t.id for t in TEMPLATES}), 165)
        judges = {}
        for template in TEMPLATES:
            with self.subTest(template=template.id):
                for _ in range(32):
                    item = generate(template)
                    self.assertTrue(question.check(item, item["answer"]))
                    if question.qtype(item) == question.T_JUDGE:
                        judges.setdefault(template.id, set()).add(item["answer"])
        self.assertEqual(len(judges), 31)
        for key, answers in judges.items():
            self.assertEqual(answers, {0, 1}, key)

    def test_value_equivalence(self):
        self.assertEqual(question.option_key("1/2"), question.option_key("0.5"))
        self.assertEqual(question.option_key("−0"), question.option_key("0.0"))

    def test_wrong_answer_is_rejected(self):
        random.seed(20)
        item = generate(TEMPLATES[0])
        item["answer"] = 999
        with self.assertRaises(AssertionError):
            verify(item)


if __name__ == "__main__":
    unittest.main()
