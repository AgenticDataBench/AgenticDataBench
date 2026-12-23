"""Tasks that ask for one exact list of names must reject a list padded with other names.

Every check is read from tasks/dev.jsonl and runs against the committed gold file.
"""
import csv
import json
import logging
from pathlib import Path
import sys
import tempfile
import unittest


TESTBED_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTBED_ROOT))

from da_agent.evaluators.evaluation import Evaluator  # noqa: E402

# task id -> (output file with the list, number of names in the reference answer)
EXACT_LISTS = {
    "financial_44": ("output.csv", 1),
    "financial_83": ("output.csv", 19),
    "financial_167": ("output.csv", 677),
    "financial_297": ("output.csv", 5),
    "financial_311": ("output.csv", 1),
    "financial_325": ("output.csv", 3),
    "healthcare_31": ("selected_features.csv", 5),
}
WRONG_NAME = "not in the reference answer"


class ExactListTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (TESTBED_ROOT / "tasks/dev.jsonl").open(encoding="utf-8") as f:
            cls.tasks = {task["id"]: task for task in map(json.loads, f) if task["id"] in EXACT_LISTS}
        logging.disable(logging.CRITICAL)
        cls.addClassCleanup(logging.disable, logging.NOTSET)

    def list_check(self, task_id):
        """The task reduced to its list check, plus the header and names of the gold file."""
        task, (output_name, _) = dict(self.tasks[task_id]), EXACT_LISTS[task_id]
        gold_name = dict(zip(task["output_file_name"], task["gold_file_name"]))[output_name]
        task["eval_func"] = [func for func in task["eval_func"] if f"'{output_name}'" in func]
        self.assertEqual(len(task["eval_func"]), 1)
        with (TESTBED_ROOT / "gold" / task_id / gold_name).open(encoding="utf-8", newline="") as f:
            (header,), *rows = csv.reader(f)
        return task, header, [name for name, in rows]

    def score(self, task, header, names):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output" / task["id"]
            (output / "dabench").mkdir(parents=True)
            with (output / EXACT_LISTS[task["id"]][0]).open("w", encoding="utf-8", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows([[header], *([name] for name in names)])
            (output / "dabench/result.json").write_text(json.dumps({
                "trajectory": [], "finished": True, "steps": 0, "result": "",
                "result_files": {"added_files": [], "changed_files": []}}), encoding="utf-8")
            config = Path(tmp) / "task.json"
            config.write_text(json.dumps([task]), encoding="utf-8")
            evaluator = Evaluator(str(output.parent), str(TESTBED_ROOT / "gold"), timeout_seconds=60)
            return evaluator.evaluate(str(config))[0]["total_score"]

    def assert_scores(self, expected, change, header=None):
        for task_id, (_, size) in EXACT_LISTS.items():
            with self.subTest(task=task_id):
                task, gold_header, names = self.list_check(task_id)
                self.assertEqual(len(names), size)
                self.assertEqual(self.score(task, header or gold_header, change(names)), expected)

    def test_reference_answer_passes(self):
        self.assert_scores(1, lambda names: names)

    def test_order_does_not_matter(self):
        self.assert_scores(1, lambda names: names[::-1])

    def test_another_column_name_still_passes(self):
        # healthcare_31 does not say what to call the column, so agents pick their own name.
        self.assert_scores(1, lambda names: names, header="my_column")

    def test_one_extra_wrong_name_fails(self):
        self.assert_scores(0, lambda names: names + [WRONG_NAME])

    def test_one_missing_name_fails(self):
        self.assert_scores(0, lambda names: names[:-1])

    def test_one_replaced_name_fails(self):
        self.assert_scores(0, lambda names: names[:-1] + [WRONG_NAME])


if __name__ == "__main__":
    unittest.main()
