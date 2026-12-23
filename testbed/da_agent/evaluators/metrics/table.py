"""
Table Metrics Module - CSV and SQLite comparison metrics for evaluation.

This module compares tabular data:
- CSV file comparison with column matching and tolerance support
- SQLite database comparison by converting to CSVs
- Handles multiple potential gold answers
- Supports specified columns and ignore_order options

Reference: https://github.com/yiyihum/da-code/tree/main/da_agent/evaluators/metrics/table.py
"""

import bisect
from collections import Counter
import itertools
import logging
import os.path
# import operator
from typing import Any
from typing import Dict, List
import math
import random
from typing import Dict, List
import numpy as np
import pandas as pd
import sqlite3

# Upper bound on the number of (gold row, prediction row) candidate pairs that the
# record-aligned comparison scores cell by cell when it has to pair rows by content.
_PAIR_BUDGET = 4_000_000


def _normalize_column_name(name) -> str:
    return str(name).strip().lower()


class _Cells:
    """One CSV column prepared for vectorised, tolerance-aware cell comparison.

    Every cell is classified as missing, number or text. Text that reads as a finite
    number keeps its numeric value as well, so that a column pandas parsed as strings
    can still be compared with a numeric one.
    """

    MISSING, NUMBER, TEXT = 0, 1, 2
    __slots__ = ('kind', 'num', 'num_ok', 'text')

    def __init__(self, series: pd.Series):
        n = len(series)
        self.kind = np.zeros(n, dtype=np.int8)
        self.num = np.full(n, np.nan, dtype=np.float64)
        self.num_ok = np.zeros(n, dtype=bool)
        self.text = np.empty(n, dtype=object)

        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors='coerce').to_numpy(dtype=np.float64, na_value=np.nan)
            present = ~np.isnan(values)
            self.kind[present] = self.NUMBER
            self.num[present] = values[present]
            self.num_ok[present] = True
            return

        for i, value in enumerate(series.tolist()):
            if value is None or value is pd.NA or value is pd.NaT:
                continue
            if isinstance(value, (bool, np.bool_)):
                self.kind[i], self.num[i], self.num_ok[i] = self.NUMBER, float(value), True
            elif isinstance(value, (int, float, np.integer, np.floating)):
                if value != value:  # NaN
                    continue
                self.kind[i], self.num[i], self.num_ok[i] = self.NUMBER, float(value), True
            else:
                text = str(value).strip().lower()
                self.kind[i] = self.TEXT
                self.text[i] = text
                if text in ('true', 'false'):
                    self.num[i], self.num_ok[i] = float(text == 'true'), True
                else:
                    try:
                        parsed = float(text)
                    except ValueError:
                        continue
                    if math.isfinite(parsed):
                        self.num[i], self.num_ok[i] = parsed, True

    def key_tokens(self) -> list:
        """Exact, hashable identity of every cell, used to group rows by key."""
        tokens = []
        for kind, num, num_ok, text in zip(self.kind.tolist(), self.num.tolist(), self.num_ok.tolist(), self.text.tolist()):
            if kind == self.MISSING:
                tokens.append('\x00NA')
            elif num_ok:
                tokens.append(int(num) if num.is_integer() and abs(num) < 1e15 else round(num, 6))
            else:
                tokens.append(text)
        return tokens

    def sort_tokens(self) -> list:
        return [(kind, num if num_ok else 0.0, text or '')
                for kind, num, num_ok, text in zip(self.kind.tolist(), self.num.tolist(), self.num_ok.tolist(), self.text.tolist())]


def _numbers_close(a: np.ndarray, b: np.ndarray, tol: float, is_relative: bool) -> np.ndarray:
    """
    Vectorised counterpart of the scalar tolerance check used by the legacy comparison.

    The tolerance applies to finite numbers only. Next to an infinity both the difference and
    the relative allowance are infinite, and inf <= inf would accept any number; an infinity
    therefore equals nothing but the same infinity.
    """
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        finite = np.isfinite(a) & np.isfinite(b)
        if is_relative:
            a_zero, b_zero = np.abs(a) < 1e-12, np.abs(b) < 1e-12
            within = finite & (np.abs(a - b) <= tol * np.maximum(np.abs(a), np.abs(b)))
            return (a_zero & b_zero) | (~a_zero & ~b_zero & within) | (a == b)
        within = finite & (np.abs(a - b) <= np.maximum(1e-9 * np.maximum(np.abs(a), np.abs(b)), tol))
        return within | (a == b)


def _cells_agree(gold: _Cells, gold_idx, pred: _Cells, pred_idx, tol: float, is_relative: bool) -> np.ndarray:
    """Whether gold cells `gold_idx` equal prediction cells `pred_idx` (index arrays broadcast)."""
    gold_kind, pred_kind = gold.kind[gold_idx], pred.kind[pred_idx]
    agree = (gold_kind == _Cells.MISSING) & (pred_kind == _Cells.MISSING)

    both_text = (gold_kind == _Cells.TEXT) & (pred_kind == _Cells.TEXT)
    if both_text.any():
        agree = agree | (both_text & (gold.text[gold_idx] == pred.text[pred_idx]))

    numeric = ((gold_kind == _Cells.NUMBER) & (pred_kind == _Cells.NUMBER)) \
        | ((gold_kind == _Cells.NUMBER) & (pred_kind == _Cells.TEXT) & pred.num_ok[pred_idx]) \
        | ((gold_kind == _Cells.TEXT) & (pred_kind == _Cells.NUMBER) & gold.num_ok[gold_idx])
    if numeric.any():
        agree = agree | (numeric & _numbers_close(gold.num[gold_idx], pred.num[pred_idx], tol, is_relative))
    return agree


def compare_csv(output_file_name: str, gold_file_name, **options) -> Dict[str, Any]:
    """
    @args:
        output_file_name(str): the pred csv file
        gold_file_name(str|List[str]): the gold csv file or csv files, maybe multiple potential answers, not there are two answers
        option(dict): the configuration dictionary
            - specified_columns(List|List[List]): the column name that should be used to compare the two csv files
            - ignore_order(bool|List(bool)): whether to ignore the order of the rows
            - thresholds(dict): column index to tolerance mapping, e.g., {0: None, 1: 0.02}
                               None means default tolerance (0.01), otherwise use the specified value
                               This allows different tolerance for different columns (e.g., derived statistics)
            - key_columns(List|List[List]): gold column names that identify a record. Giving this option
                               (an empty list is allowed) switches on the record-aligned comparison:
                               * columns are paired by name first (case-insensitive); only a gold column
                                 whose name is absent from the output may be paired by content, so
                                 values written under the wrong header are not accepted. Nothing is
                                 paired by content when the gold file has fewer than 5 rows and the
                                 output has more than 10 other columns and more than 3 times as many
                                 as the gold file;
                               * rows are paired by key when ignore_order is True, or by position when
                                 it is False. When key_columns is non-empty, all key columns must be
                                 present in the output (by name or content) and no key may appear more
                                 times in the output than in the gold file;
                               * a column scores only if every gold record agrees with the prediction
                                 row it was paired with;
                               * every gold row is compared.
                               Without this option each column is compared on its own, which cannot
                               detect values attached to the wrong record.
            - abs_thresholds(dict): column name or index to absolute tolerance, for columns whose
                               precision the task fixes. A rate reported to four decimals is checked
                               with {'rate': 5e-5}; the default absolute tolerance of 0.01 would
                               accept any value within one percentage point. Takes precedence over
                               thresholds for the same column.
            - na_equivalent(dict): column name to a value that may stand in for a missing gold cell,
                               e.g. {'rate': 0} when a rate with a zero denominator can be reported
                               either as empty or as 0. Only cells that are empty in the gold file
                               are affected. Requires key_columns.
            - exact_row_count(bool|None|List[bool|None]): whether the output must have exactly as many
                               rows as the gold file, otherwise every compared column fails. Defaults
                               to None (automatic): True when no key columns are specified
                               (key_columns is None or []), and False when non-empty key_columns are
                               given (where duplicate keys exceeding gold multiplicity are still
                               rejected). Pass True or False explicitly to override.
            - alternatives(dict|List[dict]): for tasks in which several records are equally correct
                               (ties at the cut of a top-N list, several entities sharing the best
                               value) and the task does not say which of them to report.
                               {'file': csv, 'group_by': [gold column names]}: the file lists every
                               acceptable record with the columns of the gold file, the gold file's
                               own records included; records that share their values in the
                               group_by columns may stand in for one another. The gold file stays
                               one correct answer and fixes how many records each group
                               contributes. Before the comparison, every gold record that the
                               output replaced with another listed record of its group is swapped
                               for that record. A listed record counts as present in the output
                               only if one output row reproduces it in all compared columns, so a
                               record that is not listed, or a listed one with a wrong value, is
                               still compared with the gold record and fails. Requires key_columns
                               and ignore_order=True.
    @return:
        dict: {'score': float, 'errors': list[str]}
            - score: the similarity score (0.0 to 1.0)
            - errors: detailed error messages including missing columns
    """
    assert options.keys() <= {'specified_columns', 'ignore_order', 'thresholds', 'key_columns', 'abs_thresholds', 'na_equivalent', 'exact_row_count', 'alternatives'}, f"Unexpected options: {options.keys()}"
    if isinstance(gold_file_name, List):
        specified_columns = options.get('specified_columns', [[]]*len(gold_file_name))
        # score_rule = options.get('score_rule', ['divide']*len(gold_file_name))
        ignore_order = options.get('ignore_order', [True]*len(gold_file_name))
        # total_scores = options.get('total_scores', [1]*len(gold_file_name))
        key_columns = options.get('key_columns', [None]*len(gold_file_name))
        exact_row_count = options.get('exact_row_count', None)
        if not isinstance(exact_row_count, List):
            exact_row_count = [exact_row_count]*len(gold_file_name)
        alternatives = options.get('alternatives', None)
        if not isinstance(alternatives, List):
            alternatives = [alternatives]*len(gold_file_name)
    elif isinstance(gold_file_name, str):
        specified_columns = [options.get('specified_columns', [])]
        # score_rule = [options.get('score_rule', 'divide')]
        ignore_order = [options.get('ignore_order', True)]
        # total_scores = [options.get('total_scores', 1)]
        key_columns = [options.get('key_columns', None)]
        exact_row_count = [options.get('exact_row_count', None)]
        alternatives = [options.get('alternatives', None)]
        gold_file_name = [gold_file_name]
    # Resolve exact_row_count=None automatically: unkeyed comparisons (key_columns is None or [])
    # require an exact row count by default to prevent grid/superset padding, while keyed
    # comparisons default to False (still forbidding duplicate keys beyond gold multiplicity).
    exact_row_count = [
        (key is None or len(key) == 0) if exact is None else bool(exact)
        for exact, key in zip(exact_row_count, key_columns)
    ]
    thresholds = options.get('thresholds', {})
    abs_thresholds = options.get('abs_thresholds', {}) or {}
    na_equivalent = options.get('na_equivalent', {}) or {}
    if na_equivalent and all(key is None for key in key_columns):
        raise ValueError("na_equivalent needs key_columns: cells can only be matched to their gold counterparts once records are aligned")
    for alternative, key, unordered in zip(alternatives, key_columns, ignore_order):
        if alternative is None:
            continue
        if not isinstance(alternative, dict) or set(alternative) != {'file', 'group_by'}:
            raise ValueError("alternatives must be {'file': csv file, 'group_by': [gold column names]}")
        if key is None or not unordered:
            raise ValueError("alternatives needs key_columns and ignore_order=True: accepted records are swapped in before records are aligned by key")
    default_abs_tol = 1e-2  # default absolute tolerance

    def resolve_threshold_keys(thresholds_dict, gold_df):
        """
        Convert threshold keys from column names to column indices.
        Args:
            thresholds_dict: dict with keys as column indices (int) or column names (str)
            gold_df: gold DataFrame to lookup column indices
        Returns:
            dict: thresholds with keys converted to column indices
        """
        resolved = {}
        for key, value in thresholds_dict.items():
            if isinstance(key, int):
                resolved[key] = value
            elif isinstance(key, str):
                # Column name: find index in gold_df
                if key in gold_df.columns:
                    resolved[gold_df.columns.get_loc(key)] = value
                else:
                    logging.warning(f"Threshold column '{key}' not found in gold file, available columns: {list(gold_df.columns)}")
            else:
                logging.warning(f"Invalid threshold key type: {type(key)}, expected int (column index) or str (column name)")
        return resolved

    def get_tolerance_info(col_idx, thresholds_dict):
        """
        Get tolerance info for a specific column index.
        Returns: (tolerance_value, is_relative)
        - If column not in thresholds: (default_abs_tol, False) - use absolute tolerance
        - If column in thresholds with None: (0.01, True) - use relative tolerance with default 0.01
        - If column in thresholds with value: (value, True) - use relative tolerance with specified value
        """
        if col_idx in thresholds_dict:
            tol = thresholds_dict[col_idx]
            if isinstance(tol, tuple) and len(tol) == 2 and tol[0] == 'abs':
                return (tol[1], False)  # absolute tolerance from abs_thresholds
            if tol is None:
                return (0.01, True)  # relative tolerance, default 0.01
            return (tol, True)  # relative tolerance, specified value
        return (default_abs_tol, False)  # absolute tolerance, default 0.01

    def values_close(a, b, tol, is_relative):
        """Shared tolerance check for both ordered and ignore_order paths"""
        if math.isinf(a) or math.isinf(b):
            return a == b  # an infinity equals only the same infinity
        if is_relative:
            if abs(a) < 1e-12 and abs(b) < 1e-12:
                return True  # both near zero
            if abs(a) < 1e-12 or abs(b) < 1e-12:
                return False  # one is zero, the other is not
            return abs(a - b) / max(abs(a), abs(b)) <= tol
        return math.isclose(a, b, abs_tol=tol)

    def normalize_value(val, tol, is_relative=False):
        """Normalize value for hashing - round floats for tolerance, lowercase strings"""
        if pd.isna(val):
            return "__NA__"
        elif isinstance(val, (int, float)):
            if not math.isfinite(val):
                return float(val)  # no grid cell to round to; matches only the same infinity
            if is_relative:
                # Relative tolerance: snap onto a shared log-scale grid so two
                # values within tol land in the same bucket (mirrors the shared
                # linear grid used for absolute tolerance). Snapping with each
                # value's own step abs(val)*tol would give every value its own
                # grid, degrading relative tolerance to exact float equality.
                if val == 0 or tol <= 0:
                    return ("rel", 0.0 if val == 0 else float(val))
                sign = 1 if val > 0 else -1
                # Same bucket => |log|a| - log|b|| < log1p(tol) => rel error < tol
                # (conservative: sharing a bucket implies within tolerance)
                scaled = math.log(abs(val)) / math.log1p(tol)
                if not math.isfinite(scaled):
                    return ("rel", float(val))
                return ("rel", sign, round(scaled))
            actual_tol = tol
            if actual_tol <= 0:
                return float(val)
            scaled = val / actual_tol
            if not math.isfinite(scaled):
                return float(val)
            try:
                rounded = round(scaled) * actual_tol
            except OverflowError:
                return float(val)
            if not math.isfinite(rounded):
                return float(val)
            return rounded
        elif isinstance(val, str):
            return val.lower().strip()
        return val

    def vector_to_hashable(v, tol, is_relative=False, do_sort=False):
        """Convert vector to hashable tuple for fast comparison"""
        normalized = [normalize_value(x, tol, is_relative) for x in v]
        if do_sort:
            normalized = sorted(normalized, key=lambda x: (x == "__NA__", str(x)))
        return tuple(normalized)

    def vectors_match(v1, v2, col_idx, ignore_order_=False, thresholds_dict={}, exact_len=True):
        tol, is_relative = get_tolerance_info(col_idx, thresholds_dict)
        if ignore_order_:
            is_num = lambda x: isinstance(x, (int, float)) and not pd.isna(x)
            if exact_len:
                # 1-to-1 multiset match: lengths, multiplicities, and sorted numeric
                # pairings must all match (no extra rows or subset-only matching).
                if len(v1) != len(v2):
                    return False
                gold_numeric = sorted(float(x) for x in v1 if is_num(x))
                pred_numeric = sorted(float(x) for x in v2 if is_num(x))
                if len(gold_numeric) != len(pred_numeric):
                    return False
                for a, b in zip(gold_numeric, pred_numeric):
                    if not values_close(a, b, tol, is_relative):
                        return False
                gold_other = Counter(normalize_value(x, tol, is_relative) for x in v1 if not is_num(x))
                pred_other = Counter(normalize_value(x, tol, is_relative) for x in v2 if not is_num(x))
                return gold_other == pred_other

            # Subset membership check (only used when extra rows are explicitly allowed,
            # e.g. content-based column lookup for keyed tables with exact_row_count=False).
            pred_numeric = sorted(float(x) for x in v2 if is_num(x))
            pred_other = {normalize_value(x, tol, is_relative) for x in v2 if not is_num(x)}
            for x in v1:
                if is_num(x):
                    xf = float(x)
                    i = bisect.bisect_left(pred_numeric, xf)
                    neighbors = (pred_numeric[j] for j in (i - 1, i) if 0 <= j < len(pred_numeric))
                    if not any(values_close(xf, b, tol, is_relative) for b in neighbors):
                        return False
                else:
                    if normalize_value(x, tol, is_relative) not in pred_other:
                        return False
            return True
        else:
            # Exact match mode: lengths and order must match
            if len(v1) != len(v2):
                return False
            for a, b in zip(v1, v2):
                if pd.isna(a) and pd.isna(b):
                    continue
                elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    if not values_close(float(a), float(b), tol, is_relative):
                        return False
                elif isinstance(a, str) and isinstance(b, str):
                    # Case-insensitive string comparison
                    if a.lower().strip() != b.lower().strip():
                        return False
                elif a != b:
                    return False
            return True

    def too_wide_to_pair_by_content(pred, gold, reserved):
        """
        Whether the output has too many columns to look a gold column up by its values.
        A gold column whose name is absent from the output may match any other column, so
        when the gold file has only a few rows each extra column is one more guess: a
        single row of 201 numbers matched a one-value gold file. Columns that carry a gold
        column's name are not counted, and are still compared as usual. With more rows a
        whole column can't be guessed, so extra columns are harmless there.
        """
        return len(gold) < 5 and len(pred.columns) - len(reserved) > max(10, 3 * len(gold.columns))

    def csv_score(pred, gold, specified_columns_=[], score_rule_='divide', ignore_order_=False, total_scores_=1, thresholds_={}, exact_row_count_=True):
        """
        Compare CSV files and return detailed score, errors, and meaning.
        Returns:
            tuple: (score, errors, meaning)
            errors: list of strings, each containing column name, match score, and unmatched values
            meaning: string describing what the comparison did with the specified parameters
        """
        # Build mapping from filtered column index to original column index
        if specified_columns_ != []:
            gold_cols = gold.loc[:, specified_columns_]
            # Map filtered index to original index
            original_col_indices = [gold.columns.get_loc(col) for col in specified_columns_]
            compared_names = list(specified_columns_)
        else:
            gold_cols = gold
            # No filtering, so indices are the same
            original_col_indices = list(range(len(gold.columns)))
            compared_names = list(gold.columns)

        n_gold, n_pred = len(gold), len(pred)
        length_mismatch = ((not ignore_order_) or exact_row_count_) and n_pred != n_gold

        pred_names = list(pred.columns)
        exact_pos, norm_pos = {}, {}
        for pos, name in enumerate(pred_names):
            exact_pos.setdefault(name, pos)
            norm_pos.setdefault(_normalize_column_name(name), pos)

        def by_name(col):
            if col in exact_pos:
                return exact_pos[col]
            return norm_pos.get(_normalize_column_name(col))

        # A prediction column that carries the name of a gold column is reserved for that
        # gold column so it cannot stand in for a differently named column.
        reserved = {by_name(col) for col in gold.columns if by_name(col) is not None}

        too_wide = too_wide_to_pair_by_content(pred, gold, reserved)

        t_gold_list = gold_cols.transpose().values.tolist()
        t_pred_list = pred.transpose().values.tolist()
        used_pred_cols = set()

        def find_matching_pred_col(col_name, gold_col, orig_idx):
            named_pos = by_name(col_name)
            if named_pos is not None:
                if named_pos in used_pred_cols:
                    return None
                if vectors_match(gold_col, t_pred_list[named_pos], orig_idx,
                                 ignore_order_=ignore_order_, thresholds_dict=thresholds_,
                                 exact_len=exact_row_count_):
                    used_pred_cols.add(named_pos)
                    return named_pos
                return None
            if too_wide:
                return None
            for j, pred_col in enumerate(t_pred_list):
                if j in reserved or j in used_pred_cols:
                    continue
                if vectors_match(gold_col, pred_col, orig_idx,
                                 ignore_order_=ignore_order_, thresholds_dict=thresholds_,
                                 exact_len=exact_row_count_):
                    used_pred_cols.add(j)
                    return j
            return None

        def build_unmatched_error(col_name, gold_col, tol, is_rel, rule_note):
            pred_normalized_sets = []
            for pred_col in t_pred_list:
                normalized = [normalize_value(x, tol, is_relative=is_rel) for x in pred_col]
                pred_normalized_sets.append(set(normalized))

            shuffled_gold = gold_col.copy()
            random.shuffle(shuffled_gold)
            unmatched = []
            max_count = 50
            max_str_len = 5000
            for val in shuffled_gold:
                val_norm = normalize_value(val, tol, is_relative=is_rel)
                found_val = any(val_norm in pred_set for pred_set in pred_normalized_sets)
                if not found_val:
                    unmatched.append(val)
                    if len(unmatched) >= max_count:
                        break
                    sample_str = ", ".join([str(v) for v in unmatched])
                    if len(sample_str) >= max_str_len:
                        break

            if unmatched:
                if len(unmatched) == len(gold_col) and all(isinstance(x, str) for x in gold_col):
                    logging.warning(f"{col_name}: no values matched, scoring 0 for entire column")
                full_str = ", ".join([str(v) for v in unmatched])
                sample_str = full_str[:max_str_len] + "..." if len(full_str) > max_str_len else full_str
                return f"Column '{col_name}' does not match: expected values {sample_str} but none found in prediction ({rule_note})"
            return f"Column '{col_name}' does not match: values are completely different from expected ({rule_note})"

        errors = []
        if length_mismatch:
            reason = "rows are compared in order" if not ignore_order_ else "exact row count is required"
            for col_name in compared_names:
                errors.append(
                    f"Column '{col_name}' does not match: output has {n_pred} rows but gold has {n_gold} rows, and {reason}"
                )
            pre_score = 0.0
        elif score_rule_ == "all":
            pre_score = total_scores_
            for i, gold_col in enumerate(t_gold_list):
                orig_idx = original_col_indices[i]
                col_name = compared_names[i]
                tol, is_rel = get_tolerance_info(orig_idx, thresholds_)
                if find_matching_pred_col(col_name, gold_col, orig_idx) is None:
                    pre_score = 0
                    errors.append(build_unmatched_error(
                        col_name, gold_col, tol, is_rel,
                        "score_rule='all' requires all columns to match"
                    ))
        elif score_rule_ == "divide":
            matches = 0
            total = len(t_gold_list) if t_gold_list else 1

            for i, gold_col in enumerate(t_gold_list):
                orig_idx = original_col_indices[i]
                col_name = compared_names[i]
                tol, is_rel = get_tolerance_info(orig_idx, thresholds_)
                if find_matching_pred_col(col_name, gold_col, orig_idx) is not None:
                    matches += total_scores_
                else:
                    errors.append(build_unmatched_error(
                        col_name, gold_col, tol, is_rel,
                        "score_rule='divide' scores each column independently"
                    ))

            pre_score = matches / total

        # Build meaning description
        if specified_columns_:
            meaning = f"Compared {len(t_gold_list)} specified columns: {', '.join(specified_columns_)}"
        else:
            meaning = f"Compared all {len(t_gold_list)} columns in the CSV files"

        if ignore_order_:
            meaning += " (ignoring row order)"
        if exact_row_count_:
            meaning += ", exact row count"

        if score_rule_ == "all":
            meaning += " with score rule 'all' (all columns must match for full score)"
        else:
            meaning += f" with score rule 'divide' (score = matched columns / total columns)"

        meaning += f". Score: {pre_score:.2f}/{total_scores_}"

        return pre_score, errors, meaning

    def record_aligned_score(pred, gold, specified_columns_=[], key_columns_=[], ignore_order_=True, thresholds_={}, na_equivalent_={}, exact_row_count_=False):
        """
        Compare CSV files record by record (see key_columns in compare_csv).

        Every gold row is paired with a distinct prediction row, then each compared
        column scores only if all pairs agree on it. Pairing can only ever prove a
        match: a column passes exactly when the paired prediction cells equal the gold
        cells, so no choice of pairing can award credit to a wrong table.

        Returns the same (score, errors, meaning) triple as csv_score.
        """
        from scipy.optimize import linear_sum_assignment

        compared = list(specified_columns_) if specified_columns_ else list(gold.columns)
        key_columns_ = list(key_columns_)
        unknown = [c for c in compared + key_columns_ if c not in gold.columns]
        if unknown:
            raise KeyError(f"Columns {unknown} are not in the gold file, available columns: {list(gold.columns)}")
        n_gold, n_pred = len(gold), len(pred)

        gold_cells, pred_cells = {}, {}

        def gcell(col):
            if col not in gold_cells:
                gold_cells[col] = _Cells(gold[col])
            return gold_cells[col]

        def pcell(pos):
            if pos not in pred_cells:
                pred_cells[pos] = _Cells(pred.iloc[:, pos])
            return pred_cells[pos]

        def tolerance_of(col):
            return get_tolerance_info(gold.columns.get_loc(col), thresholds_)

        unknown_na = [col for col in na_equivalent_ if col not in gold.columns]
        if unknown_na:
            raise KeyError(f"na_equivalent columns {unknown_na} are not in the gold file, available columns: {list(gold.columns)}")

        def agree_on(col, pos, g_idx, p_idx):
            """Whether gold cells g_idx of `col` agree with cells p_idx of prediction column `pos`."""
            tol, is_rel = tolerance_of(col)
            gold_c, pred_c = gcell(col), pcell(pos)
            agree = _cells_agree(gold_c, g_idx, pred_c, p_idx, tol, is_rel)
            if col in na_equivalent_:
                # An empty gold cell also accepts the configured stand-in value.
                stand_in = np.float64(na_equivalent_[col])
                agree = agree | ((gold_c.kind[g_idx] == _Cells.MISSING) & pred_c.num_ok[p_idx]
                                 & _numbers_close(pred_c.num[p_idx], stand_in, tol, is_rel))
            return agree

        # ---- 1. Pair gold columns with prediction columns: by name first, by content otherwise.
        pred_names = list(pred.columns)
        exact_pos, norm_pos = {}, {}
        for pos, name in enumerate(pred_names):
            exact_pos.setdefault(name, pos)
            norm_pos.setdefault(_normalize_column_name(name), pos)

        def by_name(col):
            if col in exact_pos:
                return exact_pos[col]
            return norm_pos.get(_normalize_column_name(col))

        needed = list(dict.fromkeys(key_columns_ + compared))
        mapping = {col: by_name(col) for col in needed if by_name(col) is not None}
        # A prediction column that carries the name of a gold column is that column,
        # so it can never stand in for a differently named one.
        reserved = {by_name(col) for col in gold.columns if by_name(col) is not None}

        too_wide = too_wide_to_pair_by_content(pred, gold, reserved)

        def content_candidates(col):
            if too_wide:
                return []
            gold_values = gold[col].tolist()
            orig_idx = gold.columns.get_loc(col)
            return [pos for pos in range(len(pred_names))
                    if pos not in reserved
                    and vectors_match(gold_values, pred.iloc[:, pos].tolist(), orig_idx,
                                      ignore_order_=ignore_order_, thresholds_dict=thresholds_,
                                      exact_len=exact_row_count_)]

        taken, alternates = set(), {}
        for col in needed:  # key columns come first in `needed`
            if col in mapping:
                continue
            candidates = [pos for pos in content_candidates(col) if pos not in taken]
            if candidates:
                mapping[col] = candidates[0]
                taken.add(candidates[0])
                alternates[col] = candidates[1:]

        # ---- 2. Pair every gold row with a distinct prediction row.
        pair = np.full(n_gold, -1, dtype=np.int64)
        used = np.zeros(n_pred, dtype=bool)
        value_cols = [col for col in compared if col in mapping]
        token_cache = {}

        def row_tokens(side, cols, kind):
            """Per-row tuples over `cols`: exact identities (kind='key') or sortable values (kind='sort')."""
            columns = []
            for col in cols:
                token_id = (side, col, kind)
                if token_id not in token_cache:
                    cells = gcell(col) if side == 'gold' else pcell(mapping[col])
                    token_cache[token_id] = cells.key_tokens() if kind == 'key' else cells.sort_tokens()
                columns.append(token_cache[token_id])
            return lambda i: tuple(column[i] for column in columns)

        def assign(g_idx, p_idx, cols, require_full=False):
            """
            Pair rows g_idx with distinct rows p_idx so that as many cells as possible agree.
            With require_full only pairs that agree on every column in `cols` are kept.
            """
            g_idx, p_idx = list(g_idx), list(p_idx)
            if not cols or len(g_idx) * len(p_idx) > _PAIR_BUDGET:
                if require_full:
                    return
                # Nothing to tell rows apart, or too many candidates to score pairwise.
                # Pair the rows that are identical outside the key columns (these rows are
                # the ones whose keys did not match), then line up the rest in sorted order.
                if cols:
                    order = sorted(cols, key=lambda col: col in key_columns_)
                    identity_cols = [col for col in order if col not in key_columns_] or order
                    gold_identity = row_tokens('gold', identity_cols, 'key')
                    pred_identity = row_tokens('pred', identity_cols, 'key')
                    buckets = {}
                    for p in p_idx:
                        buckets.setdefault(pred_identity(p), []).append(p)
                    rest_g = []
                    for g in g_idx:
                        bucket = buckets.get(gold_identity(g))
                        if bucket:
                            p = bucket.pop(0)
                            pair[g] = p
                            used[p] = True
                        else:
                            rest_g.append(g)
                    g_idx = sorted(rest_g, key=row_tokens('gold', order, 'sort'))
                    p_idx = sorted((p for bucket in buckets.values() for p in bucket), key=row_tokens('pred', order, 'sort'))
                for g, p in zip(g_idx, p_idx):
                    pair[g] = p
                    used[p] = True
                return
            g_arr = np.asarray(g_idx, dtype=np.int64)[:, None]
            p_arr = np.asarray(p_idx, dtype=np.int64)[None, :]
            agreement = np.zeros((len(g_idx), len(p_idx)), dtype=np.int32)
            for col in cols:
                agreement += agree_on(col, mapping[col], g_arr, p_arr)
            # Maximising the number of agreeing cells finds a pairing in which every
            # row agrees completely whenever such a pairing exists.
            rows, cols_idx = linear_sum_assignment(agreement, maximize=True)
            for r, q in zip(rows, cols_idx):
                if require_full and agreement[r, q] < len(cols):
                    continue
                pair[g_idx[r]] = p_idx[q]
                used[p_idx[q]] = True

        length_mismatch = ((not ignore_order_) or exact_row_count_) and n_pred != n_gold
        missing_key_cols = [k for k in key_columns_ if k not in mapping] if (ignore_order_ and key_columns_) else []
        duplicate_key_errors = []

        if length_mismatch:
            pass
        elif not ignore_order_:
            m = min(n_gold, n_pred)
            pair[:m] = np.arange(m)
            used[:m] = True
        elif key_columns_:
            if not missing_key_cols:
                gold_tokens = {k: gcell(k).key_tokens() for k in key_columns_}
                pred_tokens = {k: pcell(mapping[k]).key_tokens() for k in key_columns_}

                def grouped(g_rows_, p_rows_, keys):
                    """Yield (key, gold rows, prediction rows) that share the same values in `keys`."""
                    gold_groups, pred_groups = {}, {}
                    for i in g_rows_:
                        gold_groups.setdefault(tuple(gold_tokens[k][i] for k in keys), []).append(i)
                    for j in p_rows_:
                        key = tuple(pred_tokens[k][j] for k in keys)
                        if key in gold_groups:
                            pred_groups.setdefault(key, []).append(j)
                    for key, g_idx in gold_groups.items():
                        if key in pred_groups:
                            yield key, g_idx, pred_groups[key]

                non_key_cols = [col for col in value_cols if col not in key_columns_]
                for key_val, g_idx, p_idx in grouped(range(n_gold), range(n_pred), key_columns_):
                    if len(p_idx) > len(g_idx):
                        # Reject duplicate rows for the same key beyond gold multiplicity so
                        # an output cannot list multiple candidate answers for one key.
                        used[p_idx] = True
                        duplicate_key_errors.append(
                            f"key {key_val!r} appears {len(p_idx)} times in output, expected {len(g_idx)}"
                        )
                    elif len(g_idx) == 1 and len(p_idx) == 1:
                        pair[g_idx[0]] = p_idx[0]
                        used[p_idx[0]] = True
                    else:
                        assign(g_idx, p_idx, non_key_cols)

                # Partial-key and unmatched-key recovery is allowed only when candidate
                # prediction rows do not outnumber the remaining gold rows
                # (len(p_idx) <= len(g_idx) and len(p_left) <= len(g_left)). This lets
                # honest exact-sized answers with synonym key labels still align, while
                # blocking padded/fake-key grid cherry-picking.
                for n_kept in range(len(key_columns_) - 1, 0, -1):
                    for kept in itertools.combinations(key_columns_, n_kept):
                        g_left, p_left = np.flatnonzero(pair < 0), np.flatnonzero(~used)
                        if not len(g_left) or not len(p_left):
                            break
                        for _, g_idx, p_idx in grouped(g_left.tolist(), p_left.tolist(), list(kept)):
                            if len(p_idx) <= len(g_idx):
                                assign(g_idx, p_idx, non_key_cols, require_full=True)

                g_left, p_left = np.flatnonzero(pair < 0), np.flatnonzero(~used)
                if len(g_left) and len(p_left) and len(p_left) <= len(g_left):
                    assign(g_left, p_left, value_cols)
        else:
            # Unkeyed record-aligned comparison (key_columns == []): pair whole rows by content.
            g_left, p_left = np.flatnonzero(pair < 0), np.flatnonzero(~used)
            if len(g_left) and len(p_left):
                assign(g_left, p_left, value_cols)

        # ---- 3. Score each compared column on the paired rows.
        g_rows = np.flatnonzero(pair >= 0)
        n_unpaired = n_gold - len(g_rows)

        def plain(value):
            """Python scalar for error messages (numpy scalars print with their type name)."""
            return value.item() if isinstance(value, np.generic) else value

        def describe(i):
            if key_columns_:
                return ", ".join(f"{k}={plain(gold[k].iloc[i])}" for k in key_columns_)
            return f"row {i}"

        matches = 0
        total = len(compared) if compared else 1
        errors = []
        for col in compared:
            if length_mismatch:
                reason = "rows are compared in order" if not ignore_order_ else "exactly that many rows are expected"
                errors.append(f"Column '{col}' does not match: output has {n_pred} rows but gold has {n_gold} rows, and {reason}")
                continue
            if missing_key_cols:
                errors.append(
                    f"Column '{col}' does not match: required key column(s) {missing_key_cols} not found in output"
                )
                continue
            if col not in mapping:
                errors.append(f"Column '{col}' does not match: the output has no column with this name and no other output column carries its values")
                continue
            options_ = [mapping[col]] + [pos for pos in alternates.get(col, []) if pos not in taken]
            first_failure = None
            for pos in options_:
                agree = agree_on(col, pos, g_rows, pair[g_rows])
                if n_unpaired == 0 and bool(agree.all()):
                    if pos != mapping[col]:
                        mapping[col] = pos
                        taken.add(pos)
                    first_failure = None
                    matches += 1
                    break
                if first_failure is None:
                    first_failure = (pos, agree)
            else:
                pos, agree = first_failure
                bad = g_rows[~agree]
                examples = "; ".join(
                    f"[{describe(i)}] expected {plain(gold[col].iloc[i])!r}, got {plain(pred.iloc[pair[i], pos])!r}"
                    for i in bad[:3].tolist())
                detail = f"{len(bad) + n_unpaired} of {n_gold} gold records disagree with the output row they were paired with"
                if n_unpaired:
                    detail += f" ({n_unpaired} gold records have no counterpart in the output)"
                if duplicate_key_errors:
                    detail += f"; duplicate keys rejected ({'; '.join(duplicate_key_errors[:3])})"
                if examples:
                    detail += f", e.g. {examples}"
                errors.append(f"Column '{col}' (output column '{pred_names[pos]}') does not match: {detail}")

        pre_score = matches / total

        if specified_columns_:
            meaning = f"Compared {len(compared)} specified columns: {', '.join(map(str, compared))}"
        else:
            meaning = f"Compared all {len(compared)} columns in the CSV files"
        if not ignore_order_:
            meaning += " with rows paired in file order"
        elif key_columns_:
            meaning += f" with records aligned on key columns: {', '.join(map(str, key_columns_))}"
        else:
            meaning += " with rows paired as whole records"
        if exact_row_count_:
            meaning += ", an exact row count"
        meaning += " and columns paired by name (score = matched columns / total columns)"
        meaning += f". Score: {pre_score:.2f}/1"

        return pre_score, errors, meaning

    def swap_in_alternatives(pred, gold, listed, group_by_, specified_columns_=[], thresholds_={}):
        """
        The gold file with every record that the output replaced by an equally acceptable
        record swapped for that record (see alternatives in compare_csv).

        Records of `gold` and of `listed` that agree on the `group_by_` columns may stand in for
        one another. For each group the result holds as many records as `gold` does: the gold
        records found in the output, then the listed records that an output row reproduces in
        every compared column, then gold records again until the group is full. Each record of
        the result is a gold record or a listed one, so the swap can only turn the gold file
        into another correct answer.
        """
        from collections import Counter

        compared = list(specified_columns_) if specified_columns_ else list(gold.columns)
        group_by_ = list(group_by_)
        unknown = [c for c in group_by_ + compared if c not in gold.columns]
        if unknown:
            raise KeyError(f"Columns {unknown} are not in the gold file, available columns: {list(gold.columns)}")
        missing = [c for c in gold.columns if c not in listed.columns]
        if missing:
            raise KeyError(f"The alternatives file lacks the gold columns {missing}, available columns: {list(listed.columns)}")
        listed = listed[list(gold.columns)].reset_index(drop=True)
        n_pred = len(pred)

        # Output columns are taken by name only: a row can be recognised as a listed record
        # only where the output says which column is which.
        exact_pos, norm_pos = {}, {}
        for pos, name in enumerate(pred.columns):
            exact_pos.setdefault(name, pos)
            norm_pos.setdefault(_normalize_column_name(name), pos)
        positions = {col: exact_pos.get(col, norm_pos.get(_normalize_column_name(col))) for col in compared}
        if n_pred == 0 or any(pos is None for pos in positions.values()):
            return gold

        token_cols = list(dict.fromkeys(group_by_ + compared))
        gold_c = {col: _Cells(gold[col]) for col in token_cols}
        listed_c = {col: _Cells(listed[col]) for col in token_cols}
        pred_c = {col: _Cells(pred.iloc[:, positions[col]]) for col in compared}

        def tokens(cells, cols, n):
            columns = [cells[col].key_tokens() for col in cols]
            return [tuple(column[i] for column in columns) for i in range(n)]

        gold_group, listed_group = tokens(gold_c, group_by_, len(gold)), tokens(listed_c, group_by_, len(listed))
        gold_record, listed_record = tokens(gold_c, compared, len(gold)), tokens(listed_c, compared, len(listed))
        gold_rows, listed_rows = {}, {}
        for i, group in enumerate(gold_group):
            gold_rows.setdefault(group, []).append(i)
        for j, group in enumerate(listed_group):
            listed_rows.setdefault(group, []).append(j)

        block = max(1, _PAIR_BUDGET // n_pred)
        all_pred = np.arange(n_pred)[None, :]
        keep_gold = np.ones(len(gold), dtype=bool)
        swapped_in = []
        for group, g_rows in gold_rows.items():
            own = Counter(gold_record[i] for i in g_rows)
            # Records the group offers besides the gold file's own, each listed once.
            others, seen = [], set(own)
            for j in listed_rows.get(group, []):
                if listed_record[j] not in seen:
                    seen.add(listed_record[j])
                    others.append(j)
            if not others:
                continue
            # Which of the group's records does the output contain? The gold file's own
            # records are looked up first, so they stay wherever the output has them.
            candidates = [('gold', i) for i in g_rows] + [('listed', j) for j in others]
            found, used = [], set()
            for start in range(0, len(candidates), block):
                part = candidates[start:start + block]
                agree = np.ones((len(part), n_pred), dtype=bool)
                for col in compared:
                    tol, is_rel = get_tolerance_info(gold.columns.get_loc(col), thresholds_)
                    for side, cells in (('gold', gold_c[col]), ('listed', listed_c[col])):
                        rows_ = [r for r, (s_, _) in enumerate(part) if s_ == side]
                        if rows_:
                            idx = np.asarray([part[r][1] for r in rows_], dtype=np.int64)[:, None]
                            agree[rows_] &= _cells_agree(cells, idx, pred_c[col], all_pred, tol, is_rel)
                for r, candidate in enumerate(part):
                    if len(found) == len(g_rows):
                        break
                    free = next((p for p in np.flatnonzero(agree[r]).tolist() if p not in used), None)
                    if free is not None:
                        found.append(candidate)
                        used.add(free)
                if len(found) == len(g_rows):
                    break
            taken = [j for side, j in found if side == 'listed']
            if not taken:
                continue
            # The swapped-in records take the places of gold records the output does not have.
            present = {i for side, i in found if side == 'gold'}
            absent = [i for i in g_rows if i not in present]
            keep_gold[absent[len(absent) - len(taken):]] = False
            swapped_in.extend(taken)

        if not swapped_in:
            return gold
        return pd.concat([gold[keep_gold], listed.iloc[swapped_in]], ignore_index=True)

    output = []
    output_errors = []
    output_meanings = []
    output_data = None
    gold_data = None

    if not os.path.exists(output_file_name):
        return {
            'score': 0,
            'errors': ['Output file does not exist'],
            'meaning': f"Failed to compare CSV files: output file '{os.path.basename(output_file_name)}' does not exist",
            'output_data': None,
            'gold_data': None
        }

    try:
        df1 = pd.read_csv(output_file_name, low_memory=False)
        if df1.empty:
            return {
                'score': 0,
                'errors': ['Output file is empty'],
                'meaning': f"Failed to compare CSV files: output file '{os.path.basename(output_file_name)}' is empty",
                'output_data': None,
                'gold_data': None
            }
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        logging.warning(f"Failed to read result CSV {output_file_name}: {e}")
        return {
            'score': 0,
            'errors': [f'Failed to read result CSV: {e}'],
            'meaning': f"Failed to compare CSV files: error reading output file '{os.path.basename(output_file_name)}': {e}",
            'output_data': None,
            'gold_data': None
        }

    for i in range(len(gold_file_name)):
        try:
            df2 = pd.read_csv(gold_file_name[i], low_memory=False)
            if df2.empty:
                output.append(0)
                output_errors.append(['Gold file is empty'])
                output_meanings.append(f"Gold file '{os.path.basename(gold_file_name[i])}' is empty")
                continue
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
            logging.warning(f"Failed to read expected CSV {gold_file_name[i]}: {e}")
            output.append(0)
            output_errors.append([f'Failed to read gold CSV: {e}'])
            output_meanings.append(f"Error reading gold file '{os.path.basename(gold_file_name[i])}': {e}")
            continue

        if len(df1) < len(df2):
            output.append(0)
            output_errors.append([f'Row count mismatch: output has {len(df1)} rows, gold has {len(df2)} rows (output too short)'])
            output_meanings.append(f"Failed: output ({len(df1)} rows) has fewer rows than gold ({len(df2)} rows)")
            continue

        # Save output_data and gold_data (incremental to_string to avoid full conversion on large files)
        for head_n in [10, 100, 1000, None]:
            output_str = df1.head(head_n).to_string() if head_n else df1.to_string()
            if len(output_str) >= 1000 or head_n is None:
                break

        if len(output_str) < 1000:
            output_data = output_str
        else:
            output_data = output_str[:1000] + f"\n..."

        for head_n in [10, 100, 1000, None]:
            gold_str = df2.head(head_n).to_string() if head_n else df2.to_string()
            if len(gold_str) >= 1000 or head_n is None:
                break

        if len(gold_str) < 1000:
            gold_data = gold_str
        else:
            gold_data = gold_str[:1000] + f"\n..."

        # Resolve threshold column names to indices using gold file columns
        resolved_thresholds = resolve_threshold_keys(thresholds, df2)
        for col_idx, abs_tol in resolve_threshold_keys(abs_thresholds, df2).items():
            resolved_thresholds[col_idx] = ('abs', abs_tol)

        if key_columns[i] is not None:
            gold_records = df2
            if alternatives[i] is not None:
                listed_records = pd.read_csv(alternatives[i]['file'], low_memory=False)
                gold_records = swap_in_alternatives(df1, df2, listed_records, alternatives[i]['group_by'], specified_columns_=specified_columns[i], thresholds_=resolved_thresholds)
            pre_score, errors, meaning = record_aligned_score(df1, gold_records, specified_columns_=specified_columns[i], key_columns_=key_columns[i], ignore_order_=ignore_order[i], thresholds_=resolved_thresholds, na_equivalent_=na_equivalent, exact_row_count_=exact_row_count[i])
            if alternatives[i] is not None:
                meaning += f" Records listed in '{os.path.basename(alternatives[i]['file'])}' were accepted in place of gold records with the same {', '.join(map(str, alternatives[i]['group_by'])) or 'position in the answer'}."
        else:
            pre_score, errors, meaning = csv_score(df1, df2, specified_columns_=specified_columns[i], ignore_order_=ignore_order[i], thresholds_=resolved_thresholds, exact_row_count_=exact_row_count[i])
        output.append(pre_score)
        output_errors.append(errors)
        output_meanings.append(meaning)

    max_idx = output.index(max(output)) if output else 0
    best_meaning = output_meanings[max_idx] if output else f"Failed to compare: no valid gold files"
    return {
        'score': max(output) if output else 0,
        'errors': output_errors[max_idx] if output else [],
        'meaning': best_meaning,
        'output_data': output_data,
        'gold_data': gold_data
    }


def compare_sqlite(output_file_name: str, gold_file_name: str, **options) -> Dict[str, Any]:
    """
    @args:
        output_file_name(str): the pred database
        gold_file_name(str|List[str]): the gold database or database files, maybe multiple potential answers
        option(dict): the configuration dictionary
            - specified_schema(dict): the specified schema for the tables, e.g. {"table1": ["col1", "col2"], "table2": ["colA", "colB"]}
                                     if a table's value is None, compare all columns of that table
            - ignore_order(bool|List(bool)): whether to ignore the order of the rows (can be dict per table)
    @return:
        dict: {'score': float, 'errors': list[str], 'meaning': str}
            - score: the similarity score (0.0 to 1.0)
            - errors: detailed error messages including missing tables or columns
            - meaning: description of what was compared
    """
    assert options.keys() <= {'specified_schema', 'ignore_order'}, f"Unexpected options: {options.keys()}"
    if isinstance(gold_file_name, List):
        specified_schema = options.get('specified_schema', [{}]*len(gold_file_name))
    elif isinstance(gold_file_name, str):
        specified_schema = [options.get('specified_schema', {})]
        gold_file_name = [gold_file_name]

    def convert_to_csvs(db_path, schema, max_rows=10000):
        """ Convert specified tables in a SQLite database to CSV files and return their paths. """
        csv_dir = os.path.dirname(db_path)
        csv_paths = []
        table_names = []
        conn = sqlite3.connect(db_path)
        try:
            for table_name in schema:
                column_names = schema[table_name]
                if column_names is None:
                    query = f"SELECT * FROM {table_name} LIMIT {max_rows}"
                else:
                    cols_str = ", ".join([f'"{col}"' for col in column_names])
                    query = f"SELECT {cols_str} FROM {table_name} LIMIT {max_rows}"
                df = pd.read_sql_query(query, conn)
                csv_path = os.path.join(csv_dir, f"_{table_name}.csv")
                df.to_csv(csv_path, index=False)
                csv_paths.append(csv_path)
                table_names.append(table_name)
        except Exception as e:
            logging.warning(f"Error converting table {table_name} from {db_path}: {e}")
        finally:
            conn.close()
        return csv_paths, table_names

    def get_table_names(db_path):
        if not os.path.exists(db_path):
            logging.warning(f"Database file does not exist: {db_path}")
            return []
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        conn.close()
        return [table[0] for table in tables]

    def get_table_schema(db_path, table_name):
        """Get the schema (column names) of a table"""
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(f"PRAGMA table_info({table_name});")
        columns = cursor.fetchall()
        conn.close()
        return [col[1] for col in columns]

    output_data = None
    gold_data = None

    # Check if output file exists
    if not os.path.exists(output_file_name):
        return {
            'score': 0,
            'errors': ['Output database file does not exist'],
            'meaning': f"Failed to compare SQLite databases: output file '{os.path.basename(output_file_name)}' does not exist",
            'output_data': None,
            'gold_data': None
        }
    output_tables = get_table_names(output_file_name)
    if not output_tables:
        return {
            'score': 0,
            'errors': ['Output database is empty or invalid'],
            'meaning': f"Failed to compare SQLite databases: output database '{os.path.basename(output_file_name)}' is empty or invalid",
            'output_data': None,
            'gold_data': None
        }

    # Compare with each gold database
    output_scores = []
    output_errors = []
    output_meanings = []

    for i in range(len(gold_file_name)):
        gold_db = gold_file_name[i]

        if not os.path.exists(gold_db):
            logging.warning(f"Gold database file does not exist: {gold_db}")
            output_scores.append(0)
            output_errors.append([f'Gold database file does not exist: {os.path.basename(gold_db)}'])
            output_meanings.append(f"Gold database '{os.path.basename(gold_db)}' does not exist")
            continue

        # Get table names from gold database
        gold_tables = get_table_names(gold_db)
        if not gold_tables:
            logging.warning(f"Gold database is empty or invalid: {gold_db}")
            output_scores.append(0)
            output_errors.append([f'Gold database is empty or invalid: {os.path.basename(gold_db)}'])
            output_meanings.append(f"Gold database '{os.path.basename(gold_db)}' is empty or invalid")
            continue

        # Get tables to compare
        if specified_schema[i]:
            # Use specified tables from schema
            tables_to_compare = list(specified_schema[i].keys())
            # Check if all specified tables exist in gold database
            missing_gold_tables = [t for t in tables_to_compare if t not in gold_tables]
            if missing_gold_tables:
                logging.warning(f"Specified tables not found in gold database: {missing_gold_tables}")
                output_scores.append(0)
                output_errors.append([f"Specified tables not found in gold database: {', '.join(missing_gold_tables)}"])
                output_meanings.append(f"Failed: specified tables {missing_gold_tables} not in gold database")
                continue

            # Check if all specified tables exist in output database
            missing_output_tables = [t for t in tables_to_compare if t not in output_tables]
            if missing_output_tables:
                logging.warning(f"Specified tables not found in output database: {missing_output_tables}")
                output_scores.append(0)
                output_errors.append([f"Specified tables not found in output database: {', '.join(missing_output_tables)}"])
                output_meanings.append(f"Failed: specified tables {missing_output_tables} not in output database")
                continue
        else:
            # Compare all tables that exist in both databases
            tables_to_compare = sorted(list(set(output_tables) & set(gold_tables)))
            missing_gold_tables = sorted(list(set(gold_tables) - set(output_tables)))
            missing_output_tables = sorted(list(set(output_tables) - set(gold_tables)))

            if missing_gold_tables:
                logging.warning(f"Tables missing in output database: {missing_gold_tables}")

            if missing_output_tables:
                logging.info(f"Extra tables in output database: {missing_output_tables}")

        if not tables_to_compare:
            output_scores.append(0)
            output_errors.append(['No common tables to compare'])
            output_meanings.append("Failed: no common tables between databases")
            continue

        # Build schema for conversion
        schema_to_use = {}
        for table_name in tables_to_compare:
            if specified_schema[i] and table_name in specified_schema[i]:
                schema_to_use[table_name] = specified_schema[i][table_name]
            else:
                # Compare all columns
                schema_to_use[table_name] = None

        # Convert tables to CSV files
        gold_csvs, gold_table_names = convert_to_csvs(gold_db, schema_to_use)
        pred_csvs, pred_table_names = convert_to_csvs(output_file_name, schema_to_use)

        if len(pred_csvs) != len(gold_csvs) or len(pred_csvs) == 0:
            output_scores.append(0)
            output_errors.append([f"Failed to convert tables to CSV: pred={len(pred_csvs)}, gold={len(gold_csvs)}"])
            output_meanings.append(f"Failed to convert tables to CSV for comparison")
            # Clean up temp CSVs
            for p in gold_csvs + pred_csvs:
                if os.path.exists(p):
                    os.remove(p)
            continue

        # Compare each table
        table_scores = []
        table_errors = []

        for j, table_name in enumerate(tables_to_compare):
            # Get specified columns for this table
            if specified_schema[i] and table_name in specified_schema[i]:
                specified_cols = specified_schema[i][table_name]
                if specified_cols is None:
                    # Compare all columns - pass empty list to compare_csv to compare all
                    specified_cols = []
            else:
                specified_cols = []

            csv_result = compare_csv(
                pred_csvs[j],
                gold_csvs[j],
                specified_columns=specified_cols,
                ignore_order=False
                # score_rule='divide'
            )

            table_scores.append(csv_result['score'])
            if csv_result['errors']:
                table_errors.extend([f"Table '{table_name}': {err}" for err in csv_result['errors']])

            # Check schema differences when comparing all columns
            if specified_cols == []:
                gold_schema = get_table_schema(gold_db, table_name)
                pred_schema = get_table_schema(output_file_name, table_name)

                # Find missing or extra columns
                missing_cols = set(gold_schema) - set(pred_schema)
                extra_cols = set(pred_schema) - set(gold_schema)

                if missing_cols:
                    table_errors.append(f"Table '{table_name}': missing columns in output: {', '.join(missing_cols)}")
                    logging.warning(f"Table '{table_name}': missing columns {missing_cols}")

                if extra_cols:
                    logging.info(f"Table '{table_name}': extra columns in output: {', '.join(extra_cols)}")

        if table_scores:
            overall_score = (sum(table_scores) / len(table_scores))
            meaning = f"Compared {len(table_scores)} tables with score rule 'divide' (score = average of table scores)"
        else:
            overall_score = 0
            meaning = "No tables compared"

        # Add table count to meaning
        meaning += f". Tables: {', '.join(tables_to_compare)}"

        # Add schema info to meaning
        if specified_schema[i]:
            meaning += f" (with specified schema: {specified_schema[i]})"
        else:
            meaning += f" (comparing all common tables)"

        # Add row count info
        try:
            gold_rows = sum(len(pd.read_csv(csv)) for csv in gold_csvs)
            pred_rows = sum(len(pd.read_csv(csv)) for csv in pred_csvs)
            meaning += f". Total rows - gold: {gold_rows}, output: {pred_rows}"
        except:
            pass

        output_scores.append(overall_score)
        output_errors.append(table_errors)
        output_meanings.append(meaning)

        # Clean up temp CSV files
        for p in gold_csvs + pred_csvs:
            if os.path.exists(p):
                os.remove(p)

    if not output_scores:
        return {
            'score': 0,
            'errors': ['No valid gold databases to compare'],
            'meaning': 'Failed: no valid gold databases',
            'output_data': None,
            'gold_data': None
        }

    max_idx = output_scores.index(max(output_scores))
    best_meaning = output_meanings[max_idx]

    return {
        'score': max(output_scores),
        'errors': output_errors[max_idx],
        'meaning': best_meaning,
        'output_data': output_data,
        'gold_data': gold_data
    }
