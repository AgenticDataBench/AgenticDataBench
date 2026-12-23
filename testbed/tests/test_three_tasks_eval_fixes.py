"""Regression tests for gold/eval fixes on financial_52, financial_71, and transportation_28.

All three tasks keep their original question text unchanged; this suite verifies:
- financial_52 accepts all three valid exact lists (39/44/38 rows) and rejects padded/missing/corrupted lists.
- financial_71 accepts all four valid exact tables (3/133/134/103 rows) and rejects padded/swapped/corrupted tables.
- transportation_28 evaluates output.json against both reference orderings without failing on the unspecifiable output.csv.
"""

import csv
import json
import logging
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

TESTBED_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTBED_ROOT))

from da_agent.evaluators.evaluation import Evaluator  # noqa: E402


class ThreeTasksEvalFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        targets = {"financial_52", "financial_71", "transportation_28"}
        with (TESTBED_ROOT / "tasks/dev.jsonl").open(encoding="utf-8") as f:
            cls.tasks = {t["id"]: t for t in map(json.loads, f) if t["id"] in targets}
        logging.disable(logging.CRITICAL)
        cls.addClassCleanup(logging.disable, logging.NOTSET)

    def _eval_task(self, task_id, write_outputs_fn):
        task = dict(self.tasks[task_id])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "output" / task_id
            (out_dir / "dabench").mkdir(parents=True)
            write_outputs_fn(out_dir)
            (out_dir / "dabench/result.json").write_text(
                json.dumps(
                    {
                        "trajectory": [],
                        "finished": True,
                        "steps": 1,
                        "result": "Task completed",
                        "result_files": {"added_files": [], "changed_files": []},
                    }
                ),
                encoding="utf-8",
            )
            cfg_path = tmp_path / "task.json"
            cfg_path.write_text(json.dumps([task], ensure_ascii=False), encoding="utf-8")
            ev = Evaluator(str(out_dir.parent), str(TESTBED_ROOT / "gold"), timeout_seconds=60)
            return ev.evaluate(str(cfg_path))[0]["total_score"]

    def _read_gold_csv(self, task_id, filename):
        with (TESTBED_ROOT / "gold" / task_id / filename).open(encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        return rows[0], rows[1:]

    def _write_csv(self, path, header, rows):
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    def test_financial_52_valid_golds_and_order_invariance(self):
        expected_sizes = {
            "result.csv": 39,
            "result_all_holdings_mv.csv": 44,
            "result_all_holdings_ratio.csv": 38,
        }
        for fname, size in expected_sizes.items():
            header, rows = self._read_gold_csv("financial_52", fname)
            self.assertEqual(len(rows), size)
            for label, h, r in [
                ("exact", header, rows),
                ("reversed", header, list(reversed(rows))),
                ("alt_header", ["my_fund"], rows),
            ]:
                with self.subTest(gold=fname, case=label):
                    score = self._eval_task(
                        "financial_52",
                        lambda d, h=h, r=r: self._write_csv(d / "output.csv", h, r),
                    )
                    self.assertEqual(score, 1.0)

    def test_financial_52_rejects_padding_missing_and_replacement(self):
        for fname in ("result.csv", "result_all_holdings_mv.csv", "result_all_holdings_ratio.csv"):
            header, rows = self._read_gold_csv("financial_52", fname)
            cases = [
                ("plus_one_wrong", rows + [["不存在的测试基金A"]]),
                ("superset_padding", rows + [[f"多余基金_{i}"] for i in range(50)]),
                ("minus_one", rows[:-1]),
                ("replaced_one", rows[:-1] + [["不存在的测试基金A"]]),
            ]
            for label, mutated in cases:
                with self.subTest(gold=fname, case=label):
                    score = self._eval_task(
                        "financial_52",
                        lambda d, h=header, r=mutated: self._write_csv(d / "output.csv", h, r),
                    )
                    self.assertEqual(score, 0.0)

    def test_financial_71_valid_golds_and_order_invariance(self):
        expected_sizes = {
            "result.csv": 3,
            "result_all_holdings.csv": 133,
            "result_all_holdings_raw.csv": 134,
            "result_all_holdings_mv.csv": 103,
        }
        for fname, size in expected_sizes.items():
            header, rows = self._read_gold_csv("financial_71", fname)
            self.assertEqual(len(rows), size)
            for label, r in [("exact", rows), ("reversed", list(reversed(rows)))]:
                with self.subTest(gold=fname, case=label):
                    score = self._eval_task(
                        "financial_71",
                        lambda d, h=header, r=r: self._write_csv(d / "output.csv", h, r),
                    )
                    self.assertEqual(score, 1.0)

    def test_financial_71_rejects_padding_value_swap_and_corruption(self):
        # Padding the 3-row gold with an extra row must fail.
        h3, r3 = self._read_gold_csv("financial_71", "result.csv")
        self.assertEqual(
            self._eval_task(
                "financial_71",
                lambda d: self._write_csv(d / "output.csv", h3, r3 + [["多余基金A", "某债券", "0.2000"]]),
            ),
            0.0,
        )
        # Swapping ratio_nv across records must fail on the ratio_nv column (< 1.0).
        swapped = [
            [r3[0][0], r3[0][1], r3[2][2]],
            r3[1],
            [r3[2][0], r3[2][1], r3[0][2]],
        ]
        self.assertLess(
            self._eval_task("financial_71", lambda d: self._write_csv(d / "output.csv", h3, swapped)),
            1.0,
        )

        # Padding or corrupting a row in the 133-row gold must fail/drop score.
        h133, r133 = self._read_gold_csv("financial_71", "result_all_holdings.csv")
        self.assertEqual(
            self._eval_task(
                "financial_71",
                lambda d: self._write_csv(d / "output.csv", h133, r133 + [["多余基金A", "某债券", "0.2000"]]),
            ),
            0.0,
        )
        corrupted = [list(row) for row in r133]
        corrupted[10][2] = "0.9999"
        self.assertLess(
            self._eval_task("financial_71", lambda d: self._write_csv(d / "output.csv", h133, corrupted)),
            1.0,
        )

    def test_transportation_28_evaluates_json_only(self):
        for gold_json in ("result.json", "result_month_first.json"):
            with self.subTest(gold=gold_json):
                score = self._eval_task(
                    "transportation_28",
                    lambda d, g=gold_json: shutil.copy2(
                        TESTBED_ROOT / "gold/transportation_28" / g, d / "output.json"
                    ),
                )
                self.assertEqual(score, 1.0)

        # Corrupting silhouette score must still lower the score.
        gold_obj = json.loads((TESTBED_ROOT / "gold/transportation_28/result.json").read_text(encoding="utf-8"))
        gold_obj["best_silhouette_score"] = 0.0
        score = self._eval_task(
            "transportation_28",
            lambda d: (d / "output.json").write_text(json.dumps(gold_obj), encoding="utf-8"),
        )
        self.assertLess(score, 1.0)


if __name__ == "__main__":
    unittest.main()
