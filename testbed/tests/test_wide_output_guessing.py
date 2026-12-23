"""One row holding many guesses must not match a gold file with a single value.

A gold column whose name is absent from the output may match any other column, so each
extra column was one more guess.
"""
from pathlib import Path
import json
import sys
import tempfile
import unittest


TESTBED_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTBED_ROOT))

from da_agent.evaluators.metrics.table import compare_csv  # noqa: E402


GUESSES = [f"{i / 100:.2f}" for i in range(-100, 101)]
ONE_ROW_OF_GUESSES = ",".join(f"c{i}" for i in range(len(GUESSES))) + "\n" + ",".join(GUESSES) + "\n"


class WideOutputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, name, text):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def score(self, output, gold, **options):
        return compare_csv(self.write("output.csv", output), self.write("gold.csv", gold), **options)["score"]

    def test_one_row_of_guesses_scores_zero(self):
        for options in [{}, {"ignore_order": False}, {"key_columns": []}]:
            with self.subTest(options=options):
                self.assertEqual(self.score(ONE_ROW_OF_GUESSES, "correlation\n-0.0777\n", **options), 0)

    def test_the_four_tasks_it_worked_on(self):
        with (TESTBED_ROOT / "tasks/dev.jsonl").open(encoding="utf-8") as f:
            tasks = {task["id"]: task for task in map(json.loads, f)}
        for task_id in ["ecommerce_14", "financial_425", "real_estate_15", "transportation_24"]:
            gold = TESTBED_ROOT / "gold" / task_id / "result.csv"
            for text, expected in [(ONE_ROW_OF_GUESSES, 0), (gold.read_text(encoding="utf-8"), 1)]:
                with self.subTest(task=task_id, expected=expected):
                    output = self.write("output.csv", text)
                    (check,) = tasks[task_id]["eval_func"]
                    for name, path in [("output.csv", output), ("result.csv", str(gold))]:
                        check = check.replace(repr(name), repr(path))
                    self.assertEqual(eval(check, {"compare_csv": compare_csv})["score"], expected)

    def test_a_few_extra_columns_are_still_paired_by_content(self):
        self.assertEqual(self.score("metric,n,accuracy\ntest,120,0.6989\n", "value\n0.6989\n"), 1)

    def test_a_named_column_is_found_in_a_wide_output(self):
        extra = ",".join(f"x{i}" for i in range(40))
        self.assertEqual(self.score(f"{extra},value\n" + "9," * 40 + "0.6989\n", "value\n0.6989\n"), 1)

    def test_a_wide_table_with_enough_rows_is_still_paired_by_content(self):
        rows = [(i, i * 1.5) for i in range(5)]
        gold = "value\n" + "".join(f"{v}\n" for _, v in rows)
        output = ",".join(f"x{i}" for i in range(40)) + ",result\n" + "".join("9," * 40 + f"{v}\n" for _, v in rows)
        self.assertEqual(self.score(output, gold), 1)


if __name__ == "__main__":
    unittest.main()
