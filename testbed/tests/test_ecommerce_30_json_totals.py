"""ecommerce_30: the JSON file holds four values, and the check reads three of them.

The checks are read from tasks/dev.jsonl and run against the committed gold files. The task has four
checks of equal weight, so one wrong JSON value of the three costs 1/3 of 1/4 of the score.
total_olist_electronics_orders isn't checked: the question doesn't say how to count those orders.
"""
import json
import logging
from pathlib import Path
import shutil
import sys
import tempfile
import unittest


TESTBED_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTBED_ROOT))

from da_agent.evaluators.evaluation import Evaluator  # noqa: E402

GOLD = TESTBED_ROOT / "gold/ecommerce_30"


class Ecommerce30JsonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (TESTBED_ROOT / "tasks/dev.jsonl").open(encoding="utf-8") as f:
            cls.task = next(task for task in map(json.loads, f) if task["id"] == "ecommerce_30")
        logging.disable(logging.CRITICAL)
        cls.addClassCleanup(logging.disable, logging.NOTSET)

    def scores(self, answer):
        """Total score and JSON score of the gold CSV files with `answer` as output.json."""
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output/ecommerce_30"
            (output / "dabench").mkdir(parents=True)
            for n in (1, 2, 3):
                shutil.copy(GOLD / f"result{n}.csv", output / f"output{n}.csv")
            (output / "output.json").write_text(json.dumps(answer), encoding="utf-8")
            (output / "dabench/result.json").write_text(json.dumps({
                "trajectory": [], "finished": True, "steps": 0, "result": "",
                "result_files": {"added_files": [], "changed_files": []}}), encoding="utf-8")
            config = Path(tmp) / "task.json"
            config.write_text(json.dumps([self.task]), encoding="utf-8")
            evaluator = Evaluator(str(output.parent), str(TESTBED_ROOT / "gold"), timeout_seconds=60)
            result = evaluator.evaluate(str(config))[0]
            return result["total_score"], result["info"][3]["score"]

    def assert_scores(self, answer, total, json_score):
        actual = self.scores(answer)
        self.assertAlmostEqual(actual[0], total, places=4)
        self.assertAlmostEqual(actual[1], json_score, places=4)

    # The values of gold/ecommerce_30/result.json, written out.
    RIGHT = {"macro_f1_score": 0.05977073404676798, "max_frequency_delay_bin": -14,
             "total_olist_electronics_orders": 15212, "total_ebay_listings": 6620}

    def test_right_answers_pass(self):
        self.assert_scores(self.RIGHT, 1, 1)
        self.assert_scores(dict(reversed(self.RIGHT.items())), 1, 1)
        self.assert_scores({**self.RIGHT, "macro_f1_score": 0.0598, "max_frequency_delay_bin": -14.0}, 1, 1)

    def test_other_ways_to_count_the_olist_orders_pass(self):
        for orders in (2550, 2768, 13425):  # from the saved answers
            with self.subTest(orders=orders):
                self.assert_scores({**self.RIGHT, "total_olist_electronics_orders": orders}, 1, 1)

    def test_wrong_delay_bin(self):
        for delay in (14, -13, 0, None):
            with self.subTest(delay=delay):
                self.assert_scores({**self.RIGHT, "max_frequency_delay_bin": delay}, 11 / 12, 2 / 3)

    def test_wrong_number_of_listings(self):
        # 4024 leaves out the listings without a brand: results/claude-code-qwen.json
        for listings in (4024, 6500, 0):
            with self.subTest(listings=listings):
                self.assert_scores({**self.RIGHT, "total_ebay_listings": listings}, 11 / 12, 2 / 3)

    def test_only_the_f1_score_is_right(self):
        self.assert_scores({**self.RIGHT, "max_frequency_delay_bin": 99, "total_ebay_listings": 1}, 5 / 6, 1 / 3)
        self.assert_scores({"macro_f1_score": self.RIGHT["macro_f1_score"]}, 5 / 6, 1 / 3)

    def test_wrong_f1_score_still_costs(self):
        self.assert_scores({**self.RIGHT, "macro_f1_score": 0.0534}, 11 / 12, 2 / 3)


if __name__ == "__main__":
    unittest.main()
