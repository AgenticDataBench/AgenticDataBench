"""Tasks without a result must stay visible in the evaluation summary."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest


TESTBED_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTBED_ROOT))

from evaluate import run_evaluation  # noqa: E402


class MissingResultTests(unittest.TestCase):
    """Five tasks whose gold answer is 1; each run answers some of them."""

    TASK_IDS = ["demo_1", "demo_2", "demo_3", "demo_4", "demo_5"]

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        tasks = []
        for task_id in self.TASK_IDS:
            gold = self.root / "gold" / task_id
            gold.mkdir(parents=True)
            (gold / "result.csv").write_text("value\n1\n", encoding="utf-8")
            tasks.append({"id": task_id, "domain": "tests", "gold_file_name": "result.csv",
                          "output_file_name": "output.csv", "eval_func": "compare_csv('output.csv', 'result.csv')"})
        self.tasks = self.root / "tasks.json"
        self.tasks.write_text(json.dumps(tasks), encoding="utf-8")
        (self.root / "output/run").mkdir(parents=True)

    def evaluate(self, answers):
        """Score a run with the given {task id: answer}; returns the written summary."""
        for task_id, value in answers.items():
            output = self.root / "output/run" / task_id
            (output / "dabench").mkdir(parents=True)
            (output / "output.csv").write_text(f"value\n{value}\n", encoding="utf-8")
            (output / "dabench/result.json").write_text(json.dumps({
                "trajectory": [], "finished": True, "steps": 0, "result": "output.csv",
                "result_files": {"added_files": ["output.csv"], "changed_files": []}}), encoding="utf-8")
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(io.StringIO()):
            try:
                run_evaluation(str(self.root / "output/run"), str(self.root / "gold"), str(self.tasks),
                               str(self.root / "results"), 10)
            finally:
                self.printed = printed.getvalue()
        return json.loads((self.root / "results/run.json").read_text(encoding="utf-8"))

    def test_missing_tasks_are_listed_and_count_as_zero_over_all_tasks(self):
        # Two right, two wrong, demo_4 never written: 2/4 of the results, 2/5 of the tasks.
        summary = self.evaluate({"demo_1": 1, "demo_2": 1, "demo_3": 7, "demo_5": 7})
        self.assertEqual(summary["num_tasks"], 5)
        self.assertEqual(summary["num_results"], 4)
        self.assertEqual(summary["missing_tasks"], ["demo_4"])
        self.assertAlmostEqual(summary["average_score"], 0.5)
        self.assertAlmostEqual(summary["average_score_all_tasks"], 0.4)
        self.assertAlmostEqual(summary["average_finished"], 1.0)
        self.assertAlmostEqual(summary["average_finished_all_tasks"], 0.8)
        self.assertIn("Average score (results found): 0.5\n", self.printed)
        self.assertIn("Average score (all tasks, missing = 0): 0.4\n", self.printed)

    def test_both_averages_agree_when_every_task_has_a_result(self):
        # Three of five right.
        summary = self.evaluate({"demo_1": 1, "demo_2": 1, "demo_3": 1, "demo_4": 7, "demo_5": 7})
        self.assertEqual(summary["missing_tasks"], [])
        self.assertAlmostEqual(summary["average_score"], 0.6)
        self.assertAlmostEqual(summary["average_score_all_tasks"], 0.6)

    def test_a_wrong_answer_is_not_a_missing_one(self):
        summary = self.evaluate({"demo_1": 7})
        self.assertEqual(summary["missing_tasks"], ["demo_2", "demo_3", "demo_4", "demo_5"])
        self.assertEqual(summary["average_score_all_tasks"], 0)

    def test_no_results_at_all_ends_with_a_clear_message(self):
        with self.assertRaisesRegex(SystemExit, "No results found in "):
            self.evaluate({})
        self.assertIn("Tasks without a result: 5\n  demo_1, demo_2, demo_3, demo_4, demo_5\n", self.printed)
        self.assertFalse((self.root / "results/run.json").exists())


if __name__ == "__main__":
    unittest.main()
