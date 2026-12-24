"""Three tasks whose rows are named by a label: a dataset, a risk factor or a data source.

The checks are read from tasks/dev.jsonl and run against the committed gold files. A number only
counts in the row with the right label. healthcare_17 asks for sorted rows, so half of its score
is the row order; healthcare_20 and tourism_16 don't ask for an order. The other half of tourism_16
is its JSON check, which pairs records by total_records.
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

LABELS = {"healthcare_17": "dataset_name", "healthcare_20": "risk_factor", "tourism_16": "source"}


class RowLabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (TESTBED_ROOT / "tasks/dev.jsonl").open(encoding="utf-8") as f:
            cls.tasks = {task["id"]: task for task in map(json.loads, f) if task["id"] in LABELS}
        cls.gold = {}
        for task_id in LABELS:
            with (TESTBED_ROOT / "gold" / task_id / "result.csv").open(encoding="utf-8", newline="") as f:
                cls.gold[task_id] = list(csv.DictReader(f))
        logging.disable(logging.CRITICAL)
        cls.addClassCleanup(logging.disable, logging.NOTSET)

    def score(self, task_id, rows, columns=None):
        columns = columns or list(rows[0])
        label = LABELS[task_id]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output" / task_id
            (output / "dabench").mkdir(parents=True)
            with (output / "output.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            if "output.json" in self.tasks[task_id]["output_file_name"]:
                records = [{c: row[c] if c == label else json.loads(row[c]) for c in columns} for row in rows]
                (output / "output.json").write_text(json.dumps(records), encoding="utf-8")
            (output / "dabench/result.json").write_text(json.dumps({
                "trajectory": [], "finished": True, "steps": 0, "result": "",
                "result_files": {"added_files": [], "changed_files": []}}), encoding="utf-8")
            config = Path(tmp) / "task.json"
            config.write_text(json.dumps([self.tasks[task_id]]), encoding="utf-8")
            evaluator = Evaluator(str(output.parent), str(TESTBED_ROOT / "gold"), timeout_seconds=60)
            return evaluator.evaluate(str(config))[0]["total_score"]

    def relabelled(self, task_id, labels):
        """The gold rows with other labels, one per row."""
        return [{**row, LABELS[task_id]: label} for row, label in zip(self.gold[task_id], labels, strict=True)]

    def assert_scores(self, expected, answer):
        """Score answer(task_id) for every task in `expected`."""
        for task_id, score in expected.items():
            with self.subTest(task=task_id):
                self.assertAlmostEqual(self.score(task_id, answer(task_id)), score, places=4)

    def test_reference_answer_passes(self):
        self.assert_scores(dict.fromkeys(LABELS, 1), lambda task_id: self.gold[task_id])
        self.assert_scores(dict.fromkeys(LABELS, 1), lambda task_id: [
            {c: row[c] for c in reversed(row)} for row in self.gold[task_id]])

    def test_other_spellings_of_the_labels_pass(self):
        spellings = {
            "healthcare_17": ["Sleep", " insurance ", "STROKE", "diabetes", "heart_disease",
                              "chronic_kidney_disease", "thrombosis"],
            "healthcare_20": ["Age", "BMI", "glucose", "blood_pressure"],
            "tourism_16": ["airbnb", "FISETIO_Indoor", "FISETIO_Outdoor", "TripAdvisor Indonesia"],
        }
        self.assert_scores(dict.fromkeys(LABELS, 1), lambda task_id: self.relabelled(task_id, spellings[task_id]))

    def test_row_order_counts_only_where_the_question_asks_for_it(self):
        self.assert_scores({"healthcare_17": 0.5, "healthcare_20": 1, "tourism_16": 1},
                           lambda task_id: self.gold[task_id][::-1])
        # The order in which the question lists the risk factors, with its name for bp.
        age, bmi, glucose, bp = self.gold["healthcare_20"]
        rows = [age, bmi, {**bp, "risk_factor": "blood_pressure"}, glucose]
        self.assertEqual(self.score("healthcare_20", rows), 1)

    def test_labels_of_two_rows_swapped(self):
        def swapped(task_id):
            first, second, *rest = [row[LABELS[task_id]] for row in self.gold[task_id]]
            return self.relabelled(task_id, [second, first, *rest])

        # In healthcare_17 the outlier rates of these rows, 0.0 and 0.0022, are within the tolerance,
        # so one of the six columns still counts.
        self.assert_scores({"healthcare_17": 0.5 + 1 / 12, "healthcare_20": 0, "tourism_16": 0.5}, swapped)

    def test_swapped_labels_are_found_next_to_another_spelling(self):
        labels = {
            "healthcare_17": ["insurance", "sleep", "stroke", "diabetes", "heart_disease", "ckd", "thrombosis"],
            "healthcare_20": ["bmi", "age", "glucose", "blood_pressure"],
            "tourism_16": ["FISETIO Indoor", "Airbnb", "FISETIO Outdoor", "TripAdvisor Indonesia"],
        }
        self.assert_scores({"healthcare_17": 0.5 + 1 / 12, "healthcare_20": 0, "tourism_16": 0.5},
                           lambda task_id: self.relabelled(task_id, labels[task_id]))

    def test_one_label_on_every_row(self):
        self.assert_scores({"healthcare_17": 0.5, "healthcare_20": 0, "tourism_16": 0.5},
                           lambda task_id: self.relabelled(
                               task_id, [self.gold[task_id][0][LABELS[task_id]]] * len(self.gold[task_id])))

    def test_missing_label_column(self):
        self.assert_scores({"healthcare_17": 0.5, "healthcare_20": 0, "tourism_16": 0.5}, lambda task_id: [
            {c: v for c, v in row.items() if c != LABELS[task_id]} for row in self.gold[task_id]])

    def test_extra_rows_still_fail_the_csv_check(self):
        self.assert_scores({"healthcare_17": 0, "healthcare_20": 0, "tourism_16": 0.5}, lambda task_id: [
            *self.gold[task_id], {**self.gold[task_id][0], LABELS[task_id]: "all"}])

    def test_wrong_number_under_the_right_label(self):
        # The first number of the first row is doubled: one wrong column of six or three.
        def answer(task_id):
            first, *rest = self.gold[task_id]
            column = list(first)[1]
            return [{**first, column: str(json.loads(first[column]) * 2)}, *rest]

        self.assert_scores({"healthcare_17": 5 / 6, "healthcare_20": 2 / 3}, answer)

    def test_saved_answer_passes(self):
        # results/da-agent-kimi.json, tourism_16
        rows = self.relabelled("tourism_16", ["Airbnb", "FISETIO Indoor", "FISETIO Outdoor", "TripAdvisor Indonesia"])
        self.assertEqual(self.score("tourism_16", rows), 1)


if __name__ == "__main__":
    unittest.main()
