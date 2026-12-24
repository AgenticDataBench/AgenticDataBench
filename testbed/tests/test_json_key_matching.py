"""Which output key is graded for a gold key must depend on the names, not on their order."""
from itertools import permutations
from pathlib import Path
import json
import logging
import sys
import tempfile
import unittest


TESTBED_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTBED_ROOT))

from da_agent.evaluators.metrics.myjson import compare_json, compare_json_normalized  # noqa: E402


class JsonKeyMatchingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    def scores(self, output, gold):
        """The scores of the output over every order of its keys, for both JSON metrics."""
        gold_file = self.write("gold.json", gold)
        found = set()
        for items in permutations(output.items()):
            output_file = self.write("output.json", dict(items))
            for metric in (compare_json, compare_json_normalized):
                found.add(metric(output_file, gold_file, thresholds={key: None for key in gold})["score"])
        return found

    def test_same_name_wins_over_a_name_that_contains_it(self):
        self.assertEqual(self.scores({"Subtotal": 90, "Total": 100}, {"total": 100}), {1.0})
        self.assertEqual(self.scores({"Subtotal": 100, "Total": 90}, {"total": 100}), {0.0})
        self.assertEqual(self.scores({"tax_id_count": 3, "taxid": 7}, {"tax_id": 7}), {1.0})

    def test_closest_of_several_containing_names_wins(self):
        output = {"discount": 7, "order_count": 40, "account_country": 3}
        self.assertEqual(self.scores(output, {"count": 40}), {1.0})
        self.assertEqual(self.scores({"shipping_price": 2, "net_price": 5}, {"price": 5}), {1.0})

    def test_equally_spelled_names_do_not_depend_on_order(self):
        self.assertEqual(len(self.scores({"unit price": 5, "Unit-Price": 6}, {"unit_price": 5})), 1)

    def test_similar_names_do_not_depend_on_order(self):
        output = {"mean_daily_net_store_income": 5, "mean_daily_net_store_margin": 6}
        self.assertEqual(len(self.scores(output, {"mean_daily_net_store_sales": 5})), 1)

    def test_filler_word_name_does_not_match_other_names(self):
        self.assertEqual(self.scores({"a": 100}, {"total": 100}), {0.0})
        self.assertEqual(self.scores({"total": 100}, {"A": 100}), {0.0})

    def test_filler_word_names_match_themselves_only(self):
        gold = {"AN": 3, "TO": 8}
        self.assertEqual(self.scores({"an": 3, "to": 8}, gold), {1.0})
        self.assertEqual(self.scores({"TO": 3}, gold), {0.0})

    def test_lenient_matches_are_kept(self):
        for output_key, gold_key in [
            ("Unit Price", "unit_price"),
            ("unit-price", "unit_price"),
            ("unit_price_usd", "unit_price"),
            ("price", "unit_price"),
            ("price_unit", "unit_price"),
            ("averge_price", "average_price"),
            ("discount", "count"),
        ]:
            with self.subTest(output_key=output_key, gold_key=gold_key):
                self.assertEqual(self.scores({output_key: 5}, {gold_key: 5}), {1.0})

    def test_a_key_that_belongs_to_another_field_is_not_reused(self):
        self.assertEqual(self.scores({"Net_Price": 5}, {"price": 5, "net_price": 5}), {0.5})


if __name__ == "__main__":
    unittest.main()
