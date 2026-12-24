"""Regression coverage for numeric tolerance and evaluator path binding.

Windows path tests simulate path construction; they do not replace a native
Windows run. CSV comparisons and the native-path integration test use the
actual evaluator and metric implementations.
"""
import csv
import json
import ntpath
from pathlib import Path, PureWindowsPath
import pickle
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw


TESTBED_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTBED_ROOT.parent))
sys.path.insert(0, str(TESTBED_ROOT))

from da_agent.evaluators import evaluation  # noqa: E402
from da_agent.evaluators.metrics.image import compare_image  # noqa: E402
from da_agent.evaluators.metrics.ml import compare_model  # noqa: E402
from da_agent.evaluators.metrics.table import compare_csv  # noqa: E402


class CsvToleranceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def score(self, gold, output, **options):
        for name, values in [("gold", gold), ("output", output)]:
            with (self.root / f"{name}.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["value"])
                writer.writerows([[value] for value in values])
        return compare_csv(str(self.root / "output.csv"), str(self.root / "gold.csv"), **options)["score"]

    def test_absolute_tolerance_across_rounding_boundary(self):
        self.assertEqual(self.score([1.004], [1.006]), 1)

    def test_relative_tolerance_across_rounding_boundary(self):
        for sign in [1, -1]:
            for thresholds in [{0: None}, {"value": 0.01}]:
                with self.subTest(sign=sign, thresholds=thresholds):
                    self.assertEqual(self.score([sign * 100], [sign * 100.8], thresholds=thresholds), 1)

    def test_values_outside_tolerance_are_rejected(self):
        self.assertEqual(self.score([1], [1.02]), 0)
        self.assertEqual(self.score([100], [102], thresholds={0: 0.01}), 0)

    def test_ordered_relative_comparison_rejects_one_sided_nan(self):
        for gold, output in [([1, 2], [None, 2]), ([None, 2], [1, 2])]:
            with self.subTest(gold=gold, output=output):
                self.assertEqual(self.score(gold, output, ignore_order=False, thresholds={0: 0.01}), 0)

    def test_matching_missing_values_are_preserved(self):
        for ignore_order in [False, True]:
            with self.subTest(ignore_order=ignore_order):
                self.assertEqual(self.score([None, 2], [None, 2], ignore_order=ignore_order,
                                            thresholds={0: 0.01}), 1)

    def test_ordered_and_unordered_comparisons_remain_distinct(self):
        self.assertEqual(self.score([1, 2], [2, 1], ignore_order=True), 1)
        self.assertEqual(self.score([1, 2], [2, 1], ignore_order=False), 0)

    def test_string_normalization_is_preserved(self):
        self.assertEqual(self.score([" A ", "B"], ["b", "a"]), 1)

    def test_zero_relative_tolerance_requires_equal_values(self):
        self.assertEqual(self.score([100], [100], thresholds={0: 0}), 1)
        self.assertEqual(self.score([100], [100.0001], thresholds={0: 0}), 0)


class EvaluatorPathTests(unittest.TestCase):
    def bind_windows(self, expression, output_name="output.csv"):
        evaluator = evaluation.Evaluator(r"C:\test\new\output", r"C:\gold\tables")
        path_api = types.SimpleNamespace(join=ntpath.join, basename=ntpath.basename, exists=lambda _: True)
        task = {"id": "demo", "domain": "tests", "gold_file_name": "result.csv",
                "output_file_name": output_name, "eval_func": expression}
        with mock.patch.object(evaluation, "Path", PureWindowsPath), \
                mock.patch.object(evaluation, "os", types.SimpleNamespace(path=path_api)), \
                mock.patch.object(evaluator, "_get_trajectory_info_from_json", return_value={}):
            _, exists, _, (_, expressions) = evaluator._get_eval_config_info(task)
        self.assertTrue(exists)
        return eval(expressions[0], {"capture": lambda *args: args})

    def test_windows_backslashes_do_not_become_template_or_literal_escapes(self):
        self.assertEqual(self.bind_windows("capture('output.csv', 'result.csv')"),
                         ("C:/test/new/output/demo/output.csv", "C:/gold/tables/demo/result.csv"))

    def test_filenames_are_matched_literally(self):
        self.assertEqual(self.bind_windows("capture('output[1].csv', 'resultXcsv')", "output[1].csv"),
                         ("C:/test/new/output/demo/output[1].csv", "resultXcsv"))

    def test_repeated_placeholders_still_raise(self):
        with self.assertRaisesRegex(ValueError, "Found multiple matches for output.csv"):
            self.bind_windows("capture('output.csv', 'output.csv')")

    def test_native_paths_execute_the_csv_metric_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "path with spaces"
            output, gold = root / "outputs/demo", root / "gold/demo"
            (output / "dabench").mkdir(parents=True)
            gold.mkdir(parents=True)
            (output / "output.csv").write_text("value\n1.006\n", encoding="utf-8")
            (gold / "result.csv").write_text("value\n1.004\n", encoding="utf-8")
            result = {"trajectory": [], "finished": True, "steps": 0, "result": "output.csv",
                      "result_files": {"added_files": ["output.csv"], "changed_files": []}}
            (output / "dabench/result.json").write_text(json.dumps(result), encoding="utf-8")
            task = {"id": "demo", "domain": "tests", "gold_file_name": "result.csv",
                    "output_file_name": "output.csv", "eval_func": "compare_csv('output.csv', 'result.csv')"}
            config = root / "task.json"
            config.write_text(json.dumps([task]), encoding="utf-8")
            evaluator = evaluation.Evaluator(str(output.parent), str(gold.parent))
            self.assertEqual(evaluator.evaluate(str(config))[0]["total_score"], 1)


class CsvHardeningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_csv(self, name, content):
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return str(path)

    def grid_csv(self, col_name="value"):
        rows = "".join(f"{i / 100:.2f}\n" for i in range(-100, 101))
        return f"{col_name}\n" + rows

    def test_legacy_grid_padding_scores_zero(self):
        gold = self.write_csv("gold.csv", "metric,value\ntest_accuracy,0.6989\n")
        pred = self.write_csv("pred.csv", self.grid_csv("value"))
        res = compare_csv(pred, gold, ignore_order=True, specified_columns=["value"], thresholds={1: 0.02})
        self.assertEqual(res["score"], 0.0)

    def test_legacy_multiset_multiplicity_enforced(self):
        gold = self.write_csv("gold.csv", "value\n1\n1\n2\n")
        pred = self.write_csv("pred.csv", "value\n1\n2\n2\n")
        self.assertEqual(compare_csv(pred, gold, ignore_order=True)["score"], 0.0)

    def test_legacy_single_pred_column_cannot_match_multiple_gold_columns(self):
        gold = self.write_csv("gold.csv", "a,b\n0.5,0.5\n")
        pred = self.write_csv("pred.csv", "x\n0.5\n")
        self.assertEqual(compare_csv(pred, gold, ignore_order=True)["score"], 0.5)

    def test_unkeyed_record_aligned_defaults_to_exact_row_count(self):
        gold = self.write_csv("gold.csv", "a,b\n1,0.25\n2,0.75\n")
        padded = self.write_csv("padded.csv", "a,b\n1,0.25\n2,0.75\n3,0.99\n")
        reordered = self.write_csv("reordered.csv", "a,b\n2,0.75\n1,0.25\n")
        self.assertEqual(compare_csv(padded, gold, ignore_order=True, key_columns=[])["score"], 0.0)
        self.assertEqual(compare_csv(reordered, gold, ignore_order=True, key_columns=[])["score"], 1.0)

    def test_keyed_missing_key_column_blocks_value_fallback(self):
        gold = self.write_csv(
            "gold.csv",
            "platform,correlation_pair,coefficient\namazon,price_review,-0.0047\nebay,price_ram,0.1178\n",
        )
        pred = self.write_csv("pred.csv", self.grid_csv("value"))
        res = compare_csv(
            pred,
            gold,
            ignore_order=True,
            specified_columns=["coefficient"],
            key_columns=["platform", "correlation_pair"],
        )
        self.assertEqual(res["score"], 0.0)

    def test_keyed_fake_distinct_keys_blocked(self):
        gold = self.write_csv(
            "gold.csv",
            "platform,correlation_pair,coefficient\namazon,price_review,-0.0047\nebay,price_ram,0.1178\n",
        )
        rows = "".join(f"fake_p_{i},fake_c_{i},{i / 100:.2f}\n" for i in range(-100, 101))
        pred = self.write_csv("pred.csv", "platform,correlation_pair,coefficient\n" + rows)
        # Keys omitted from specified_columns
        res_ungraded_keys = compare_csv(
            pred,
            gold,
            ignore_order=True,
            specified_columns=["coefficient"],
            key_columns=["platform", "correlation_pair"],
        )
        self.assertEqual(res_ungraded_keys["score"], 0.0)
        # Keys included in specified_columns
        res_graded_keys = compare_csv(
            pred,
            gold,
            ignore_order=True,
            specified_columns=["platform", "correlation_pair", "coefficient"],
            key_columns=["platform", "correlation_pair"],
        )
        self.assertEqual(res_graded_keys["score"], 0.0)

    def test_keyed_partial_key_grid_blocked(self):
        gold = self.write_csv(
            "gold.csv",
            "platform,correlation_pair,coefficient\namazon,price_review,-0.0047\n",
        )
        rows = "".join(f"amazon,fake_c_{i},{i / 100:.2f}\n" for i in range(-100, 101))
        pred = self.write_csv("pred.csv", "platform,correlation_pair,coefficient\n" + rows)
        res = compare_csv(
            pred,
            gold,
            ignore_order=True,
            specified_columns=["coefficient"],
            key_columns=["platform", "correlation_pair"],
        )
        self.assertEqual(res["score"], 0.0)

    def test_keyed_duplicate_key_guessing_blocked(self):
        gold = self.write_csv("gold.csv", "group,rate\nA,0.15\nB,0.42\n")
        pred = self.write_csv(
            "pred.csv",
            "group,rate\nA,0.01\nA,0.15\nA,0.99\nB,0.42\n",
        )
        res = compare_csv(pred, gold, ignore_order=True, key_columns=["group"])
        self.assertEqual(res["score"], 0.0)

    def test_keyed_legitimate_gold_duplicate_keys_preserved(self):
        gold = self.write_csv("gold.csv", "group,item\nA,x\nA,y\nB,z\n")
        good = self.write_csv("good.csv", "group,item\nB,z\nA,y\nA,x\n")
        padded = self.write_csv("padded.csv", "group,item\nB,z\nA,y\nA,x\nA,extra\n")
        self.assertEqual(compare_csv(good, gold, ignore_order=True, key_columns=["group"])["score"], 1.0)
        self.assertEqual(compare_csv(padded, gold, ignore_order=True, key_columns=["group"])["score"], 0.0)

    def test_keyed_renamed_key_column_and_distinct_extra_rows_preserved(self):
        gold = self.write_csv("gold.csv", "RegionName,val\nNY,1.5\nCA,2.5\n")
        pred = self.write_csv("pred.csv", "region name,val\nCA,2.5\nNY,1.5\nTX,9.9\n")
        res = compare_csv(pred, gold, ignore_order=True, key_columns=["RegionName"])
        self.assertEqual(res["score"], 1.0)

    def test_keyed_synonym_key_labels_preserved_when_exact_row_count(self):
        gold = self.write_csv("gold.csv", "metric_name,metric_value\nr2_score,0.825\nmae,3.91\n")
        pred = self.write_csv("pred.csv", "metric_name,metric_value\nMAE,3.91\nR2,0.825\n")
        res = compare_csv(
            pred,
            gold,
            ignore_order=True,
            specified_columns=["metric_value"],
            key_columns=["metric_name"],
        )
        self.assertEqual(res["score"], 1.0)

    def test_csv_without_trailing_newline_not_dropped(self):
        gold = self.write_csv("gold.csv", "value\n1.004\n")
        pred = self.write_csv("pred.csv", "value\n1.006")
        self.assertEqual(compare_csv(pred, gold, ignore_order=True)["score"], 1.0)


class ImageHardeningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.gold_png = self.root / "result.png"
        self.gold_json = self.root / "result.json"
        self.gold_npy = self.root / "result.npy"
        self._make_chart_png(self.gold_png, bar_color=(31, 119, 180))
        self.gold_json.write_text(
            json.dumps({"total_subplots": 1, "subplot_0": {"type": "bar", "graph_title": "Demo"}}),
            encoding="utf-8",
        )
        np.save(self.gold_npy, np.array({"subplot_0": np.array([1.0, 2.0, 3.0])}, dtype=object), allow_pickle=True)

    @staticmethod
    def _make_chart_png(path: Path, size=(400, 300), bar_color=(31, 119, 180)):
        img = Image.new("RGB", size, (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 180, 100, 260], fill=bar_color)
        draw.rectangle([140, 120, 200, 260], fill=bar_color)
        draw.rectangle([240, 60, 300, 260], fill=bar_color)
        img.save(path)

    def _write_matching_plot_data(self, stem: str):
        (self.root / f"{stem}.json").write_text(self.gold_json.read_text(encoding="utf-8"), encoding="utf-8")
        (self.root / f"{stem}.npy").write_bytes(self.gold_npy.read_bytes())

    def test_exact_copy_with_different_filename_passes_without_plot_data(self):
        out_png = self.root / "output.png"
        out_png.write_bytes(self.gold_png.read_bytes())
        res = compare_image(str(out_png), str(self.gold_png), calculate_columns=["type"])
        self.assertEqual(res["score"], 1.0)

    def test_missing_png_scores_zero_even_with_valid_plot_data(self):
        self._write_matching_plot_data("missing_out")
        res = compare_image(str(self.root / "missing_out.png"), str(self.gold_png), calculate_columns=["type"])
        self.assertEqual(res["score"], 0.0)

    def test_corrupt_png_scores_zero_even_with_valid_plot_data(self):
        out_png = self.root / "corrupt.png"
        out_png.write_bytes(b"not a valid png")
        self._write_matching_plot_data("corrupt")
        res = compare_image(str(out_png), str(self.gold_png), calculate_columns=["type"])
        self.assertEqual(res["score"], 0.0)

    def test_1x1_white_png_scores_zero_even_with_valid_plot_data(self):
        out_png = self.root / "tiny.png"
        Image.new("RGB", (1, 1), (255, 255, 255)).save(out_png)
        self._write_matching_plot_data("tiny")
        res = compare_image(str(out_png), str(self.gold_png), calculate_columns=["type"])
        self.assertEqual(res["score"], 0.0)

    def test_large_solid_white_png_scores_zero_even_with_valid_plot_data(self):
        out_png = self.root / "blank_large.png"
        Image.new("RGB", (800, 600), (255, 255, 255)).save(out_png)
        self._write_matching_plot_data("blank_large")
        res = compare_image(str(out_png), str(self.gold_png), calculate_columns=["type"])
        self.assertEqual(res["score"], 0.0)

    def test_transparent_png_with_hidden_rgb_noise_scores_zero(self):
        out_png = self.root / "transparent.png"
        rng = np.random.default_rng(0)
        arr = rng.integers(0, 256, size=(300, 400, 4), dtype=np.uint8)
        arr[:, :, 3] = 0  # completely transparent
        Image.fromarray(arr, mode="RGBA").save(out_png)
        self._write_matching_plot_data("transparent")
        res = compare_image(str(out_png), str(self.gold_png), calculate_columns=["type"])
        self.assertEqual(res["score"], 0.0)

    def test_nearly_blank_png_with_single_dot_scores_zero(self):
        out_png = self.root / "single_dot.png"
        img = Image.new("RGB", (400, 300), (255, 255, 255))
        img.putpixel((200, 150), (0, 0, 0))
        img.save(out_png)
        self._write_matching_plot_data("single_dot")
        res = compare_image(str(out_png), str(self.gold_png), calculate_columns=["type"])
        self.assertEqual(res["score"], 0.0)

    def test_valid_redrawn_non_blank_png_falls_back_to_plot_data(self):
        out_png = self.root / "redrawn.png"
        self._make_chart_png(out_png, size=(420, 320), bar_color=(214, 39, 40))
        self._write_matching_plot_data("redrawn")
        res = compare_image(str(out_png), str(self.gold_png), calculate_columns=["type"])
        self.assertEqual(res["score"], 1.0)

    def test_malicious_pickle_npy_rejected_safely(self):
        sentinel = self.root / "pwned.txt"

        class Exploit:
            def __reduce__(self):
                return (Path.write_text, (sentinel, "executed"))

        out_png = self.root / "malicious.png"
        self._make_chart_png(out_png, size=(420, 320), bar_color=(214, 39, 40))
        (self.root / "malicious.json").write_text(self.gold_json.read_text(encoding="utf-8"), encoding="utf-8")
        # Write a crafted .npy object array containing the Exploit payload
        with open(self.root / "malicious.npy", "wb") as f:
            np.lib.format.write_array_header_1_0(f, {"descr": "|O", "fortran_order": False, "shape": ()})
            pickle.dump(Exploit(), f, protocol=4)

        res = compare_image(str(out_png), str(self.gold_png), calculate_columns=["type"])
        self.assertEqual(res["score"], 0.0)
        self.assertFalse(sentinel.exists())


class ModelHardeningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_csv(self, name, content):
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return str(path)

    def test_sports_08_and_sports_09_repeated_row_cannot_score_full_marks(self):
        cases = [
            ("sports_08", "ANOVA_H_P", 0.01),
            ("sports_09", "ANOVA_Height_P", 0.05),
        ]
        for task_id, metric_name, upper_bound in cases:
            with self.subTest(task=task_id):
                gold = str(TESTBED_ROOT / "gold" / task_id / "result.csv")
                # Reference gold still scores 1.0
                ref_res = compare_model(
                    gold,
                    gold,
                    matched_columns=["metric"],
                    calculate_columns=["value"],
                    metric="mse",
                    lower_bound=0,
                    upper_bound=upper_bound,
                )
                self.assertEqual(ref_res["score"], 1.0)

                # Repeating a single known row 22 times cannot hide the 21 missing gold rows
                repeated = self.write_csv(
                    f"{task_id}_repeated.csv",
                    "metric,value\n" + f"{metric_name},0.0\n" * 22,
                )
                res = compare_model(
                    repeated,
                    gold,
                    matched_columns=["metric"],
                    calculate_columns=["value"],
                    metric="mse",
                    lower_bound=0,
                    upper_bound=upper_bound,
                )
                self.assertAlmostEqual(res["score"], 1.0 / 22.0, places=6)
                self.assertTrue(any("21 row(s)" in err for err in res["errors"]))

    def test_healthcare_05_repeated_row_and_error_dilution_blocked(self):
        gold = str(TESTBED_ROOT / "gold" / "healthcare_05" / "result.csv")
        ref_res = compare_model(
            gold,
            gold,
            matched_columns=["test", "comparison"],
            calculate_columns=["statistic", "p_value", "significant"],
            metric="mae",
        )
        self.assertEqual(ref_res["score"], 1.0)

        # Repeating 1 matching row 4 times cannot score 1.0
        repeated = self.write_csv(
            "healthcare_05_repeated.csv",
            "test,comparison,statistic,p_value,significant\n"
            + "Dunn post-hoc,Diabetes vs Stroke,,0.0,True\n" * 4,
        )
        res = compare_model(
            repeated,
            gold,
            matched_columns=["test", "comparison"],
            calculate_columns=["statistic", "p_value", "significant"],
            metric="mae",
        )
        self.assertAlmostEqual(res["score"], 0.25, places=6)
        self.assertTrue(any("3 row(s)" in err for err in res["errors"]))

        # Providing all 4 keys with bogus values plus 10,000 copies of one right row cannot dilute MAE
        diluted = self.write_csv(
            "healthcare_05_diluted.csv",
            "test,comparison,statistic,p_value,significant\n"
            "Kruskal-Wallis,all,0.0,0.0,True\n"
            "Dunn post-hoc,Diabetes vs CKD,,0.0,True\n"
            "Dunn post-hoc,Stroke vs CKD,,0.0,True\n"
            + "Dunn post-hoc,Diabetes vs Stroke,,0.0,True\n" * 10000,
        )
        res_dil = compare_model(
            diluted,
            gold,
            matched_columns=["test", "comparison"],
            calculate_columns=["statistic", "p_value", "significant"],
            metric="mae",
        )
        self.assertEqual(res_dil["score"], 0.0)

    def test_duplicate_key_guessing_uses_first_occurrence_only(self):
        gold = self.write_csv("gold.csv", "metric,value\nA,0.5\nB,0.8\n")
        pred = self.write_csv("pred.csv", "metric,value\nA,0.0\nA,0.5\nB,0.8\n")
        res = compare_model(
            pred,
            gold,
            matched_columns=["metric"],
            calculate_columns=["value"],
            metric="mae",
            lower_bound=0.0,
            upper_bound=0.1,
        )
        # First A row (0.0) has error 0.5 -> MAE = 0.25 > upper_bound 0.1 -> score 0.0
        self.assertEqual(res["score"], 0.0)

    def test_duplicate_gold_keys_always_paired_one_to_one(self):
        gold = self.write_csv("gold.csv", "label,pred\n0,0\n0,1\n1,1\n1,0\n")
        for align_duplicates in (True, False):
            with self.subTest(align_duplicates=align_duplicates):
                res = compare_model(
                    gold,
                    gold,
                    matched_columns=["label"],
                    calculate_columns=["pred"],
                    metric="accuracy",
                    align_duplicates=align_duplicates,
                )
                self.assertEqual(res["score"], 1.0)

                # Only one row per key leaves half of gold unmatched
                half = self.write_csv(f"half_{align_duplicates}.csv", "label,pred\n0,0\n1,1\n")
                res_half = compare_model(
                    half,
                    gold,
                    matched_columns=["label"],
                    calculate_columns=["pred"],
                    metric="accuracy",
                    align_duplicates=align_duplicates,
                )
                self.assertAlmostEqual(res_half["score"], 0.5, places=6)

    def test_one_row_answers_gold_rows_that_repeat_the_same_value(self):
        # agriculture_25 repeats each country/crop/year yield once per temperature reading
        gold = self.write_csv("gold.csv", "key,temp,value\na,1,5.0\na,2,5.0\na,3,5.0\nb,1,7.0\n")

        def score(text):
            return compare_model(self.write_csv("pred.csv", text), gold, matched_columns=["key"],
                                 calculate_columns=["value"], metric="mse", lower_bound=0, upper_bound=1)["score"]

        self.assertEqual(score("key,value\na,5.0\nb,7.0\n"), 1.0)
        # Copies still don't stand in for a key the output never answered
        self.assertAlmostEqual(score("key,value\n" + "a,5.0\n" * 10), 0.75, places=6)
        self.assertAlmostEqual(score("key,value\n" + "b,7.0\n" * 10), 0.25, places=6)
        self.assertEqual(score("key,value\na,9.0\nb,7.0\n"), 0.0)

    def test_gold_keys_with_several_values_stay_one_to_one(self):
        # Predictions keyed by true label: 40x(0,0), 10x(0,1), 40x(1,1), 10x(1,0)
        cells = [("0,0", 40), ("0,1", 10), ("1,1", 40), ("1,0", 10)]
        grouped = [row for row, count in cells for _ in range(count)]
        interleaved = [row for i in range(40) for row, count in cells if i < count]
        two_rows = "0,0\n1,1\n"
        four_rows = "0,0\n0,1\n1,1\n1,0\n"
        for name, rows, four_row_score in (("grouped", grouped, 0.02), ("interleaved", interleaved, 0.04)):
            gold = self.write_csv(f"gold_{name}.csv", "label,pred\n" + "\n".join(rows) + "\n")
            for text, expected in ((two_rows, 0.02), (four_rows, four_row_score)):
                with self.subTest(order=name, rows=text.count("\n")):
                    pred = self.write_csv("pred.csv", "label,pred\n" + text)
                    res = compare_model(pred, gold, matched_columns=["label"], calculate_columns=["pred"], metric="accuracy")
                    self.assertAlmostEqual(res["score"], expected, places=6)
            self.assertEqual(
                compare_model(gold, gold, matched_columns=["label"], calculate_columns=["pred"], metric="accuracy")["score"], 1.0
            )

        # One key with two values is enough to keep the whole file one to one
        gold = self.write_csv("gold_mixed.csv", "key,value\na,5.0\na,6.0\na,5.0\nb,7.0\n")
        pred = self.write_csv("pred_mixed.csv", "key,value\na,5.0\nb,7.0\n")
        res = compare_model(pred, gold, matched_columns=["key"], calculate_columns=["value"], metric="mse", lower_bound=0, upper_bound=1)
        self.assertAlmostEqual(res["score"], 0.5, places=6)

    def test_edge_cases_occurrence_column_nan_and_dtype_mismatch(self):
        # Input already contains a column named __occurrence__
        gold = self.write_csv("gold_occ.csv", "metric,__occurrence__,value\nA,10,1.0\nB,20,2.0\n")
        pred = self.write_csv("pred_occ.csv", "metric,__occurrence__,value\nA,10,1.0\nA,10,1.0\n")
        res = compare_model(
            pred,
            gold,
            matched_columns=["metric"],
            calculate_columns=["value"],
            metric="mae",
            lower_bound=0.0,
            upper_bound=0.1,
        )
        self.assertAlmostEqual(res["score"], 0.5, places=6)

        # Incompatible key dtypes (all-empty float64 vs string) return 0 cleanly instead of raising
        gold_str = self.write_csv("gold_str.csv", "metric,value\nA,1.0\nB,2.0\n")
        pred_empty_keys = self.write_csv("pred_nan.csv", "metric,value\n,1.0\n,2.0\n")
        res_bad = compare_model(
            pred_empty_keys,
            gold_str,
            matched_columns=["metric"],
            calculate_columns=["value"],
            metric="mae",
        )
        self.assertEqual(res_bad["score"], 0.0)
        self.assertTrue(len(res_bad["errors"]) > 0)


if __name__ == "__main__":
    unittest.main()
