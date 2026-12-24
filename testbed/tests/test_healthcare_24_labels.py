"""healthcare_24 asks which disease, biomarker and confidence level each effect size belongs to.

The checks are read from tasks/dev.jsonl and run against the committed gold file. The task score
is the mean of two checks: the numbers in file order, and the labels (half of it for
confidence_level, half for an effect size that belongs to the labelled pair).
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

TASK_ID = "healthcare_24"
LABELS = ["condition", "biomarker"]


class Healthcare24LabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (TESTBED_ROOT / "tasks/dev.jsonl").open(encoding="utf-8") as f:
            cls.task = next(task for task in map(json.loads, f) if task["id"] == TASK_ID)
        with (TESTBED_ROOT / "gold" / TASK_ID / "result.csv").open(encoding="utf-8", newline="") as f:
            cls.gold = list(csv.DictReader(f))
        logging.disable(logging.CRITICAL)
        cls.addClassCleanup(logging.disable, logging.NOTSET)

    def score(self, rows, columns=None):
        columns = columns or list(rows[0])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output" / TASK_ID
            (output / "dabench").mkdir(parents=True)
            with (output / "meta_analysis_results.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            (output / "dabench/result.json").write_text(json.dumps({
                "trajectory": [], "finished": True, "steps": 0, "result": "",
                "result_files": {"added_files": [], "changed_files": []}}), encoding="utf-8")
            config = Path(tmp) / "task.json"
            config.write_text(json.dumps([self.task]), encoding="utf-8")
            evaluator = Evaluator(str(output.parent), str(TESTBED_ROOT / "gold"), timeout_seconds=60)
            return evaluator.evaluate(str(config))[0]["total_score"]

    def changed(self, **values):
        """The gold rows with whole columns replaced, one value per row."""
        return [{**row, **{col: new[i] for col, new in values.items()}} for i, row in enumerate(self.gold)]

    def relabelled(self, order):
        """The gold rows where row i carries the condition and biomarker of gold row order[i]."""
        return self.changed(**{col: [self.gold[i][col] for i in order] for col in LABELS})

    def test_reference_answer_passes_in_any_column_order(self):
        self.assertEqual(self.score(self.gold), 1)
        self.assertEqual(self.score(self.gold, list(self.gold[0])[::-1]), 1)

    def test_other_spellings_of_the_labels_pass(self):
        conditions = [row["condition"] for row in self.gold]
        biomarkers = [row["biomarker"] for row in self.gold]
        spellings = {
            "HeartDisease": {"condition": [c.replace(" ", "") for c in conditions]},
            "heart_disease": {"condition": [c.lower().replace(" ", "_") for c in conditions]},
            "Blood Pressure": {"biomarker": [b.replace("BloodP", "Blood P") for b in biomarkers]},
            "both": {"condition": [c.replace(" ", "") for c in conditions],
                     "biomarker": [b.replace("BloodP", "Blood P") for b in biomarkers]},
            "High": {"confidence_level": [row["confidence_level"].title() for row in self.gold]},
        }
        for name, values in spellings.items():
            with self.subTest(spelling=name):
                self.assertEqual(self.score(self.changed(**values)), 1)

    def test_saved_answer_with_other_data_cleaning_passes(self):
        # The final table of results/smolagents-qwen.json. The task leaves the data cleaning open,
        # and here Stroke/Glucose ranks above Diabetes/BMI.
        columns = list(self.gold[0])
        rows = [dict(zip(columns, line.split(","))) for line in (
            "Diabetes,Glucose,1.1672,0.0,0.0,high,1",
            "Stroke,Glucose,0.6948,0.0,0.0,high,2",
            "Diabetes,BMI,0.6082,0.0,0.0,high,3",
            "Diabetes,BloodPressure,0.3757,0.0,0.0,medium,4",
            "Heart Disease,BloodPressure,0.2143,0.001794,0.002153,low,5",
            "Stroke,BMI,0.21,0.002982,0.002982,low,6",
        )]
        self.assertGreater(self.score(rows), 0.999)

    def test_reversed_labels_lose_the_label_check(self):
        self.assertEqual(self.score(self.relabelled([5, 4, 3, 2, 1, 0])), 0.5)

    def test_missing_label_columns_lose_the_label_check(self):
        for missing in (["condition"], ["biomarker"], LABELS, LABELS + ["confidence_level"]):
            with self.subTest(missing=missing):
                self.assertEqual(self.score(self.gold, [c for c in self.gold[0] if c not in missing]), 0.5)

    def test_wrong_or_missing_confidence_loses_half_of_the_label_check(self):
        self.assertEqual(self.score(self.changed(confidence_level=["low"] * 6)), 0.75)
        self.assertEqual(self.score(self.gold, [c for c in self.gold[0] if c != "confidence_level"]), 0.75)

    def test_labels_swapped_within_one_confidence_level_lose_half_of_the_label_check(self):
        # Rows 1 and 2 are both "high", so only the effect sizes (1.18 and 0.6382) tell them apart.
        self.assertEqual(self.score(self.relabelled([1, 0, 2, 3, 4, 5])), 0.75)

    def test_extra_pairs_still_score_zero(self):
        extra = [{**row, "condition": "Chronic Kidney Disease"} for row in self.gold[:2]]
        self.assertEqual(self.score(self.gold + extra), 0)


if __name__ == "__main__":
    unittest.main()
