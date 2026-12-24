"""
ML Metrics Module - Machine learning evaluation metrics.

This module provides ML-specific evaluation:
- Model performance metrics (accuracy, F1, etc.)
- Prediction comparison with tolerance
- Handles sklearn-style outputs

Reference: https://github.com/yiyihum/da-code/tree/main/da_agent/evaluators/metrics/ml.py
"""

from typing import Optional, Union, Callable, Dict, Any
import logging
import math
import numpy as np
import pandas as pd
from .script.ml_script import CalculateML

TYPES = ['binary classification', 'multi classification', 'cluster', 'regression']


def _flatten_columns(frame: pd.DataFrame) -> pd.Series:
    """All cells of the frame as one Series, numeric whenever every cell is a number or a boolean."""
    flat = pd.Series(frame.to_numpy().ravel())
    try:
        return flat.astype(float)
    except (TypeError, ValueError):
        return flat

LOWER_METRICS = ["logloss_class", "logloss_total", "rmsle", "mae", "mse", "smape", "medae", "crps", "ks"]

def compare_model(
    output_file_name: str,
    gold_file_name: str,
    matched_columns: Optional[Union[list[str], list[int]]] = None,
    calculate_columns: Optional[Union[list[str], list[int]]] = None,
    metric: Union[str, Callable] = 'accuracy',
    lower_bound: float = 0.0,
    upper_bound: float = 1.0,
    align_duplicates: bool = True
) -> Dict[str, Any]:
    """
    Evaluate model performance with flexible table matching.

    Args:
        output_file_name: Path to the output/predicted CSV file
        gold_file_name: Path to the gold/expected CSV file
        matched_columns: Column names (list[str]) or indices (list[int], 0-based) for row alignment.
            Rows are paired by the values of these columns whatever their order; gold rows left
            without a partner lower the score. If None, aligns by row order (requires equal length).
        calculate_columns: Column names (list[str]) or indices (list[int], 0-based) for metric calculation.
            If None, uses all columns. Multiple columns will be flattened and concatenated.
        metric: Metric name (str) or custom function (Callable[[pd.DataFrame, pd.DataFrame], float]).
            Names map to CalculateML.calculate_<name>: accuracy, f1, r2, roc_auc_score, mae, mse, rmse,
            rmsle, smape, medae, ks, crps, logloss_class, logloss_total, quadratic_weighted_kappa,
            silhouette, and the row-aligned agreement measures pearson, spearman and adjusted_rand
            (partition agreement for cluster labels, unaffected by renaming the clusters).
            Note that ks compares the two value distributions only; it does not tell whether a
            value is attached to the right row.
        lower_bound: Lower bound for score normalization
        upper_bound: Upper bound for score normalization
        align_duplicates: Retained for backward compatibility. When matched_columns are column
            names, rows that share the same matched_columns values are always paired one to one in
            order of appearance (same rule as index-based matching), so duplicate output keys cannot
            inflate the matched row count, hide unmatched gold rows, or dilute metric errors. Only
            when every repeated key in the gold file has a single set of calculate_columns values
            does one output row count as matching all the gold rows with its key.

    Returns:
        dict: {'score': float, 'errors': list[str]}
            - score: normalized score in range [0, 1]
            - errors: detailed error messages

    Note:
        - For "lower is better" metrics (e.g., mse), set lower_bound > upper_bound
        - Score normalization: score = clamp((value - lower) / (upper - lower), 0, 1)
    """
    errors = []
    meaning = f"Evaluating model predictions using metric '{metric}' with lower_bound={lower_bound}, upper_bound={upper_bound}"
    if matched_columns is not None:
        meaning += f" and row alignment based on matched_columns={matched_columns}"
    if calculate_columns is not None:
        meaning += f", calculating on columns={calculate_columns}"

    output_data = None
    gold_data = None

    # Load CSV files (keep original error handling)
    try:
        result_df = pd.read_csv(output_file_name)
    except FileNotFoundError as e:
        logging.warning(f"Failed to read result CSV {output_file_name}: {e}")
        errors.append(f"Failed to read result CSV: {output_file_name} not found. Please ensure the file exists and is accessible.")
        return {
            'score': 0.0,
            'errors': errors,
            'meaning': meaning,
            'output_data': None,
            'gold_data': None
        }
    except pd.errors.EmptyDataError as e:
        logging.warning(f"Failed to read result CSV {output_file_name}: {e}")
        errors.append(f"Failed to read result CSV: {output_file_name} is empty or has no data. Please provide a valid CSV file with data.")
        return {
            'score': 0.0,
            'errors': errors,
            'meaning': meaning,
            'output_data': None,
            'gold_data': None
        }
    except pd.errors.ParserError as e:
        logging.warning(f"Failed to read result CSV {output_file_name}: {e}")
        errors.append(f"Failed to read result CSV: {output_file_name} has invalid CSV format. Check for parsing errors like mismatched quotes or delimiters.")
        return {
            'score': 0.0,
            'errors': errors,
            'meaning': meaning,
            'output_data': None,
            'gold_data': None
        }
    except Exception as e:
        logging.warning(f"Failed to read result CSV {output_file_name}: {e}")
        errors.append(f"Failed to read result CSV: {output_file_name} - {type(e).__name__}: {str(e)}")
        return {
            'score': 0.0,
            'errors': errors,
            'meaning': meaning,
            'output_data': None,
            'gold_data': None
        }

    try:
        gold_df = pd.read_csv(gold_file_name)
    except FileNotFoundError as e:
        logging.warning(f"Failed to read expected CSV {gold_file_name}: {e}")
        errors.append(f"Failed to read gold CSV: {gold_file_name} not found. Please ensure the gold standard file exists.")
        return {
            'score': 0.0,
            'errors': errors,
            'meaning': meaning,
            'output_data': None,
            'gold_data': None
        }
    except pd.errors.EmptyDataError as e:
        logging.warning(f"Failed to read expected CSV {gold_file_name}: {e}")
        errors.append(f"Failed to read gold CSV: {gold_file_name} is empty or has no data. Please provide a valid gold standard CSV file.")
        return {
            'score': 0.0,
            'errors': errors,
            'meaning': meaning,
            'output_data': None,
            'gold_data': None
        }
    except pd.errors.ParserError as e:
        logging.warning(f"Failed to read expected CSV {gold_file_name}: {e}")
        errors.append(f"Failed to read gold CSV: {gold_file_name} has invalid CSV format. Check for parsing errors like mismatched quotes or delimiters.")
        return {
            'score': 0.0,
            'errors': errors,
            'meaning': meaning,
            'output_data': None,
            'gold_data': None
        }
    except Exception as e:
        logging.warning(f"Failed to read expected CSV {gold_file_name}: {e}")
        errors.append(f"Failed to read gold CSV: {gold_file_name} - {type(e).__name__}: {str(e)}")
        return {
            'score': 0.0,
            'errors': errors,
            'meaning': meaning,
            'output_data': None,
            'gold_data': None
        }

    # Row alignment based on matched_columns (keep original logic, add merge option)
    match_ratio = 1.0  # Default: no penalty for unmatched rows
    cell_ratio = 1.0   # Lowered when compared cells are missing on one side only
    if matched_columns is None:
        # Original behavior: align by row order, require equal length
        if not len(gold_df) == len(result_df):
            logging.warning(f'The length of the result content is not equal to the length of the true value.')
            errors.append(f"Row count mismatch: result file has {len(result_df)} rows but gold file has {len(gold_df)} rows. Both files must have the same number of rows when matched_columns is None.")
            return {
                'score': 0.0,
                'errors': errors,
                'meaning': meaning,
                'output_data': None,
                'gold_data': None
            }
        gold_aligned = gold_df
        result_aligned = result_df
    else:
        # Handle matched_columns: support both column names (list[str]) and indices (list[int])
        if all(isinstance(col, int) for col in matched_columns):
            # Using indices: directly compare by position, allow different column names
            matched_columns_int = [col for col in matched_columns if isinstance(col, int)]
            max_index = max(matched_columns_int)
            if max_index >= len(result_df.columns) or max_index >= len(gold_df.columns):
                logging.warning(f"Column index out of range. Result columns: {len(result_df.columns)}, Gold columns: {len(gold_df.columns)}")
                errors.append(f"Column index out of range: the highest matched column index is {max_index}, but result file has {len(result_df.columns)} columns and gold file has {len(gold_df.columns)} columns. Please use valid column indices.")
                return {
                    'score': 0.0,
                    'errors': errors,
                    'meaning': meaning,
                    'output_data': None,
                    'gold_data': None
                }

            # Pair rows by the values of the matched columns, whatever the row order.
            # Rows that share a key are paired in order of appearance, and gold rows
            # left without a partner lower the score through match_ratio (same rule
            # as for name-based matching). Comparing row i with row i instead would
            # score only the rows that happen to line up and ignore all the others.
            def key_tuples(frame):
                return list(zip(*[frame.iloc[:, idx].tolist() for idx in matched_columns_int]))

            gold_positions = {}
            for pos, key in enumerate(key_tuples(gold_df)):
                gold_positions.setdefault(key, []).append(pos)
            consumed = {key: 0 for key in gold_positions}
            pairs = []  # (gold row, result row)
            for pos, key in enumerate(key_tuples(result_df)):
                queue = gold_positions.get(key)
                if queue is not None and consumed[key] < len(queue):
                    pairs.append((queue[consumed[key]], pos))
                    consumed[key] += 1

            if not pairs:
                logging.warning("No rows matched based on matched_columns")
                errors.append(f"No rows matched: after comparing the matched columns {matched_columns}, no rows in result file match the corresponding rows in gold file. Check if the matched columns contain the correct values for alignment.")
                return {
                    'score': 0.0,
                    'errors': errors,
                    'meaning': meaning,
                    'output_data': None,
                    'gold_data': None
                }

            pairs.sort()
            gold_aligned = gold_df.iloc[[g for g, _ in pairs]].reset_index(drop=True)
            result_aligned = result_df.iloc[[r for _, r in pairs]].reset_index(drop=True)

            gold_unmatched_count = len(gold_df) - len(pairs)
            if gold_unmatched_count > 0:
                match_ratio = len(pairs) / len(gold_df)
                logging.warning(f"{gold_unmatched_count} row(s) in gold file have no matching rows in output file based on matched_columns={matched_columns}")
                errors.append(f"Gold file has {gold_unmatched_count} row(s) that could not be matched to output file based on matched_columns={matched_columns}. These rows are excluded from evaluation, resulting in a match ratio of {match_ratio:.2%} applied as penalty.")
        else:
            # Using column names: align by matched columns using merge
            missing_cols = [col for col in matched_columns if col not in result_df.columns or col not in gold_df.columns]
            if missing_cols:
                logging.warning(f"Missing matched columns: {missing_cols}")
                errors.append(f"Missing matched columns in input files: columns {missing_cols} are not found in either result file or gold file. Available columns in result: {list(result_df.columns)}. Available columns in gold: {list(gold_df.columns)}.")
                return {
                    'score': 0.0,
                    'errors': errors,
                    'meaning': meaning,
                    'output_data': None,
                    'gold_data': None
                }

            merge_keys = list(dict.fromkeys(matched_columns))
            # Always pair rows sharing a key one to one in order of appearance so duplicate
            # output rows cannot inflate the matched row count, hide unmatched gold rows, or
            # dilute metric errors (same rule as index-based matching).
            gold_repeats_keys = gold_df.duplicated(subset=merge_keys).any()
            if gold_repeats_keys or result_df.duplicated(subset=merge_keys).any():
                occurrence = '__occurrence__'
                while occurrence in result_df.columns or occurrence in gold_df.columns:
                    occurrence = f'_{occurrence}_'
                result_to_merge = result_df.assign(
                    **{occurrence: result_df.groupby(merge_keys, dropna=False).cumcount()}
                )
                gold_to_merge = gold_df.assign(
                    **{occurrence: gold_df.groupby(merge_keys, dropna=False).cumcount()}
                )
                join_keys = merge_keys + [occurrence]
            else:
                occurrence = None
                result_to_merge = result_df
                gold_to_merge = gold_df
                join_keys = merge_keys

            # Inner join to keep only matched rows (strictly one-to-one per gold row)
            try:
                merged = pd.merge(
                    result_to_merge,
                    gold_to_merge,
                    on=join_keys,
                    how='inner',
                    suffixes=('_result', '_gold'),
                    validate='one_to_one',
                )
            except ValueError as e:
                logging.warning(f"Failed to align rows on matched_columns={matched_columns}: {e}")
                errors.append(
                    f"Failed to align rows on matched_columns={matched_columns}: {e}"
                )
                return {
                    'score': 0.0,
                    'errors': errors,
                    'meaning': meaning,
                    'output_data': None,
                    'gold_data': None
                }

            if occurrence is not None:
                merged = merged.drop(columns=[occurrence])

            # Check if gold has rows that don't match output. When every key in the gold file has
            # one set of calculated values, its repeated rows ask for one answer, so one output row
            # answers all of them (agriculture_25 repeats each yield once per temperature reading).
            # If any key has several (e.g. predictions keyed by true label), rows stay one to one.
            gold_matched_count = len(merged)
            if (
                gold_repeats_keys
                and 0 < len(merged) < len(gold_df)
                and calculate_columns
                and all(col in gold_df.columns for col in calculate_columns)
            ):
                key_and_values = list(dict.fromkeys(merge_keys + list(calculate_columns)))
                if not gold_df.drop_duplicates(subset=key_and_values).duplicated(subset=merge_keys).any():
                    gold_matched_count = len(gold_df.merge(merged[merge_keys].drop_duplicates(), on=merge_keys, how='inner'))
            gold_unmatched_count = len(gold_df) - gold_matched_count
            if gold_unmatched_count > 0:
                match_ratio = gold_matched_count / len(gold_df)
                logging.warning(f"{gold_unmatched_count} row(s) in gold file have no matching rows in output file based on matched_columns={matched_columns}")
                errors.append(f"Gold file has {gold_unmatched_count} row(s) that could not be matched to output file based on matched_columns={matched_columns}. These rows are excluded from evaluation, resulting in a match ratio of {match_ratio:.2%} applied as penalty.")

            if len(merged) == 0:
                logging.warning("No rows matched based on matched_columns")
                errors.append(f"No rows matched: after merging on columns {matched_columns}, no common rows were found between result and gold files. Please verify that the matched columns contain matching values in both files.")
                return {
                    'score': 0.0,
                    'errors': errors,
                    'meaning': meaning,
                    'output_data': None,
                    'gold_data': None
                }

            # Separate result and gold data
            result_cols = [col for col in merged.columns if col.endswith('_result') or col in matched_columns]
            gold_cols = [col for col in merged.columns if col.endswith('_gold') or col in matched_columns]

            result_aligned = merged[result_cols].rename(columns={col: col.replace('_result', '') for col in result_cols if col.endswith('_result')})
            gold_aligned = merged[gold_cols].rename(columns={col: col.replace('_gold', '') for col in gold_cols if col.endswith('_gold')})

    # Extract calculate_columns (flatten multiple columns)
    if calculate_columns:
        # Handle calculate_columns: support both column names (list[str]) and indices (list[int])
        if all(isinstance(col, int) for col in calculate_columns):
            calculate_columns_int = [col for col in calculate_columns if isinstance(col, int)]
            max_calc_index = max(calculate_columns_int) if calculate_columns_int else -1
            if max_calc_index >= len(result_aligned.columns) or max_calc_index >= len(gold_aligned.columns):
                logging.warning(f"Column index out of range. Result columns: {len(result_aligned.columns)}, Gold columns: {len(gold_aligned.columns)}")
                errors.append(f"Calculate column index out of range: the highest calculate column index is {max_calc_index}, but result file has {len(result_aligned.columns)} columns and gold file has {len(gold_aligned.columns)} columns after alignment. Please use valid column indices.")
                return {
                    'score': 0.0,
                    'errors': errors,
                    'meaning': meaning,
                    'output_data': None,
                    'gold_data': None
                }

            # Extract by index (allows different column names in result and gold)
            result_data = result_aligned.iloc[:, calculate_columns_int]
            gold_data = gold_aligned.iloc[:, calculate_columns_int]
        else:
            missing_calc_cols = [col for col in calculate_columns if col not in result_aligned.columns]
            if missing_calc_cols:
                logging.warning(f"Missing calculate columns in result: {missing_calc_cols}")
                errors.append(f"Missing calculate columns in result file: columns {missing_calc_cols} are not found. Available columns in aligned result: {list(result_aligned.columns)}. Please specify valid column names that exist in the result file.")
                return {
                    'score': 0.0,
                    'errors': errors,
                    'meaning': meaning,
                    'output_data': None,
                    'gold_data': None
                }

            result_data = result_aligned[calculate_columns]
            gold_calc_cols = [col for col in calculate_columns if col in gold_aligned.columns]
            if not gold_calc_cols:
                gold_calc_cols = calculate_columns
            gold_data = gold_aligned[gold_calc_cols]
    else:
        # Use all columns if calculate_columns is None
        result_data = result_aligned
        gold_data = gold_aligned

    # Calculate metric (keep CalculateML logic, add custom function support)
    if isinstance(metric, str):
        # Use CalculateML methods (keep original logic)
        metric_lower = metric.lower().strip().replace(' ', "_")
        metric_func = getattr(CalculateML, f'calculate_{metric_lower}', None)

        if metric_func:
            try:
                # Flatten multi-column data into single series for pred and label
                if len(result_data.columns) > 1:
                    # Flatten all columns into a single Series. The metric functions call
                    # .to_numpy(), which a bare ndarray does not have.
                    pred = _flatten_columns(result_data)
                    label = _flatten_columns(gold_data)
                else:
                    # Single column
                    pred = result_data.iloc[:, 0]
                    label = gold_data.iloc[:, 0]

                # Missing values: a cell that is empty on both sides agrees and is left out of
                # the metric; a cell that is empty on one side only is left out as well and
                # lowers the score in proportion (the metric functions reject NaN outright).
                pred_numeric = pd.api.types.is_numeric_dtype(getattr(pred, 'dtype', object))
                label_numeric = pd.api.types.is_numeric_dtype(getattr(label, 'dtype', object))
                if pred_numeric and label_numeric and len(pred) == len(label) and len(label) > 0:
                    pred_missing = pd.isna(np.asarray(pred, dtype=float))
                    label_missing = pd.isna(np.asarray(label, dtype=float))
                    one_sided = pred_missing ^ label_missing
                    if pred_missing.any() or label_missing.any():
                        keep = ~(pred_missing | label_missing)
                        if one_sided.any():
                            cell_ratio = 1.0 - one_sided.sum() / len(label)
                            errors.append(f"{int(one_sided.sum())} of {len(label)} compared cells are missing on one side only; they are excluded from the metric and applied as a penalty ratio of {cell_ratio:.2%}.")
                        if not keep.any():
                            score_when_empty = 0.0 if one_sided.any() else 1.0
                            return {
                                'score': score_when_empty * match_ratio,
                                'errors': errors,
                                'meaning': meaning,
                                'output_data': None,
                                'gold_data': None
                            }
                        pred = pd.Series(np.asarray(pred)[keep])
                        label = pd.Series(np.asarray(label)[keep])

                score, output = metric_func(pred, label)
                if len(output['errors']) > 0:
                    # The metric functions return 0.0 when they fail. For a "lower is
                    # better" metric that value would otherwise be read as a perfect
                    # error and normalised to a full score.
                    errors.extend(output['errors'])
                    return {
                        'score': 0.0,
                        'errors': errors,
                        'meaning': meaning,
                        'output_data': None,
                        'gold_data': None
                    }
            except ValueError as e:
                logging.warning(f"Failed to calculate metric {metric}: {e}")
                errors.append(f"Value error when calculating metric '{metric}': {str(e)}. This may be due to invalid data types, NaN values, or incompatible values between result and gold data.")
                return {
                    'score': 0.0,
                    'errors': errors,
                    'meaning': meaning,
                    'output_data': None,
                    'gold_data': None
                }
            except TypeError as e:
                logging.warning(f"Failed to calculate metric {metric}: {e}")
                errors.append(f"Type error when calculating metric '{metric}': {str(e)}. Please ensure the data types in the result and gold files are compatible with the metric requirements.")
                return {
                    'score': 0.0,
                    'errors': errors,
                    'meaning': meaning,
                    'output_data': None,
                    'gold_data': None
                }
            except Exception as e:
                logging.warning(f"Failed to calculate metric {metric}: {e}")
                errors.append(f"Failed to calculate metric '{metric}': {type(e).__name__}: {str(e)}. Please check the data format and metric compatibility.")
                return {
                    'score': 0.0,
                    'errors': errors,
                    'meaning': meaning,
                    'output_data': None,
                    'gold_data': None
                }
        else:
            logging.warning(f"Evaluation Scripts don't have metric: {metric}")
            errors.append(f"Evaluation Scripts don't have metric: '{metric}'. Available metrics are defined in CalculateML class. Please check the supported metrics or use a valid metric name.")
            return {
                'score': 0.0,
                'errors': errors,
                'meaning': meaning,
                'output_data': None,
                'gold_data': None
            }
    elif callable(metric):
        # Custom metric function (new feature)
        try:
            score = metric(result_data, gold_data)
        except Exception as e:
            logging.warning(f"Custom metric function failed: {e}")
            errors.append(f"Custom metric function failed with error: {type(e).__name__}: {str(e)}. Please verify the custom metric function implementation and input data compatibility.")
            return {
                'score': 0.0,
                'errors': errors,
                'meaning': meaning,
                'output_data': None,
                'gold_data': None
            }
    else:
        logging.warning(f"Unsupported metric type: {type(metric)}")
        errors.append(f"Unsupported metric type: {type(metric).__name__}. Metric must be either a string (metric name) or a callable function that takes two DataFrames and returns a float score.")
        return {
            'score': 0.0,
            'errors': errors,
            'meaning': meaning,
            'output_data': None,
            'gold_data': None
        }

    if not isinstance(score, (int, float, np.number)) or isinstance(score, bool) or not math.isfinite(float(score)):
        logging.warning(f"Metric '{metric}' produced a non-finite score: {score}")
        errors.append(f"Metric '{metric}' produced a non-finite score ({score}).")
        return {
            'score': 0.0,
            'errors': errors,
            'meaning': meaning,
            'output_data': None,
            'gold_data': None
        }
    score = float(score)

    if metric in LOWER_METRICS and lower_bound < upper_bound:
        lower_bound, upper_bound = upper_bound, lower_bound

    # Normalize score (keep original normalization logic)
    if upper_bound != lower_bound:
        normalized_score = (score - lower_bound) / (upper_bound - lower_bound)
        normalized_score = max(0.0, min(1.0, normalized_score))
    else:
        normalized_score = 1.0 if score == lower_bound else 0.0

    # Apply penalty for unmatched gold rows and for cells missing on one side
    normalized_score = normalized_score * match_ratio * cell_ratio

    # Save result_data and gold_data content (as CSV string) with truncation for long texts
    result_data_str = result_data.to_csv(index=False)
    gold_data_str = gold_data.to_csv(index=False)

    if len(result_data_str) < 1000:
        result_data_content = result_data_str
    else:
        result_data_content = result_data_str[:1000] + f"\n... ({len(result_data_str)} characters total)"

    if len(gold_data_str) < 1000:
        gold_data_content = gold_data_str
    else:
        gold_data_content = gold_data_str[:1000] + f"\n... ({len(gold_data_str)} characters total)"

    output_dict = {'score': normalized_score, 'errors': errors, 'meaning': meaning}
    if result_data_content is not None:
        output_dict['result_data'] = result_data_content
    if gold_data_content is not None:
        output_dict['gold_data'] = gold_data_content

    return output_dict

def compare_predictions(
    output_file_name: str,
    gold_file_name: str,
    key_columns: list[str],
    score_column: str,
    metric: str = 'auc',
    subset: Optional[Union[str, list[str]]] = None,
    lower_bound: float = 0.0,
    upper_bound: float = 1.0,
    label_column: str = 'label',
    subset_column: str = 'subset'
) -> Dict[str, Any]:
    """
    Score per-row model predictions against labels that only the gold file holds.

    The output file gives one prediction per row: the key columns and `score_column`, a score
    that is higher the more likely the row is a positive. The gold file gives, for the rows
    that are scored, the same key columns, the true 0/1 label (`label_column`) and, optionally,
    the part of the data each row belongs to (`subset_column`, e.g. train / valid / test). The
    metric is computed here from the predictions, so a figure the answer reports about itself
    (a training metric written into a test field, the result of another model) plays no part.

    Args:
        output_file_name: Path to the predictions CSV
        gold_file_name: Path to the gold CSV with keys, labels and, optionally, subsets
        key_columns: Column names that identify a row in both files
        score_column: Column of the output file that holds the predicted score
        metric:
            'auc'     ROC AUC on the rows of `subset`
            'ks'      KS statistic on the rows of `subset`: the largest value of TPR - FPR over
                      all thresholds
            'ks_gap'  |KS on subset[0] - KS on subset[1]|
            'psi'     population stability index of the scores of subset[1] against those of
                      subset[0], over ten equal-frequency bins of the subset[0] scores; it
                      does not use the labels
        subset: Name in `subset_column` of the rows to score, or the two names that 'ks_gap'
            and 'psi' compare. None scores every gold row ('auc' and 'ks' only).
        lower_bound / upper_bound: score = clamp((value - lower) / (upper - lower), 0, 1);
            give lower_bound > upper_bound for a metric where lower is better.
        label_column, subset_column: Names of these columns in the gold file

    Gold rows without a usable prediction (key absent from the output, or an empty or
    non-numeric score) are left out of the metric and lower the score in proportion. When a
    key occurs several times in the output, its first row is used.

    Returns:
        dict: {'score': normalized score in [0, 1], 'errors': list[str], 'meaning': str,
               'value': the metric before normalization, or None if it could not be computed}
    """
    from sklearn.metrics import roc_auc_score, roc_curve

    metric_name = str(metric).lower().strip()
    subsets = [] if subset is None else ([subset] if isinstance(subset, str) else list(subset))
    scope = f" on subset {subsets[0]!r}" if len(subsets) == 1 else (f" between subsets {subsets[0]!r} and {subsets[1]!r}" if len(subsets) == 2 else "")
    meaning = (f"Recomputing '{metric_name}' from the predictions in column '{score_column}' and the gold labels{scope}, "
               f"rows matched on {list(key_columns)}, normalized with lower_bound={lower_bound}, upper_bound={upper_bound}")

    def failed(message):
        return {'score': 0.0, 'errors': [message], 'meaning': meaning, 'value': None}

    if metric_name not in ('auc', 'ks', 'ks_gap', 'psi'):
        raise ValueError(f"Unknown metric '{metric}': expected 'auc', 'ks', 'ks_gap' or 'psi'")
    needed = 2 if metric_name in ('ks_gap', 'psi') else 1
    if len(subsets) > needed or (needed == 2 and len(subsets) != 2):
        raise ValueError(f"metric '{metric_name}' takes {'two subsets' if needed == 2 else 'at most one subset'}, got {subsets}")
    if upper_bound == lower_bound:
        raise ValueError("lower_bound and upper_bound must differ")

    try:
        result_df = pd.read_csv(output_file_name)
    except FileNotFoundError:
        return failed(f"Failed to read predictions: {output_file_name} not found")
    except Exception as e:
        return failed(f"Failed to read predictions {output_file_name}: {type(e).__name__}: {e}")
    gold_df = pd.read_csv(gold_file_name)

    gold_needed = list(key_columns) + ([label_column] if metric_name != 'psi' else []) + ([subset_column] if subsets else [])
    missing_gold = [col for col in gold_needed if col not in gold_df.columns]
    if missing_gold:
        raise KeyError(f"Columns {missing_gold} are not in the gold file, available columns: {list(gold_df.columns)}")

    # Output columns are looked up by name, ignoring case and surrounding blanks.
    by_name = {str(col).strip().lower(): col for col in reversed(list(result_df.columns))}
    lookup = {col: by_name.get(str(col).strip().lower()) for col in list(key_columns) + [score_column]}
    missing = [col for col, found in lookup.items() if found is None]
    if missing:
        return failed(f"Columns {missing} are not in the predictions file, available columns: {list(result_df.columns)}")

    def key_frame(frame, names):
        # Keys are compared as text, with integer-valued numbers written without a decimal part.
        def text(value):
            if pd.isna(value):
                return ''
            if isinstance(value, (float, np.floating)) and float(value).is_integer():
                return str(int(value))
            return str(value).strip()
        return pd.DataFrame({f'__key{i}': frame[name].map(text).to_numpy() for i, name in enumerate(names)})

    predictions = key_frame(result_df, [lookup[col] for col in key_columns])
    key_names = list(predictions.columns)
    predictions['__score'] = pd.to_numeric(result_df[lookup[score_column]], errors='coerce').to_numpy()
    predictions = predictions.drop_duplicates(subset=key_names, keep='first')

    gold = key_frame(gold_df, list(key_columns))
    if metric_name != 'psi':
        gold['__label'] = pd.to_numeric(gold_df[label_column], errors='coerce').to_numpy()
    if subsets:
        gold['__subset'] = gold_df[subset_column].astype(str).str.strip().to_numpy()
        gold = gold[gold['__subset'].isin([str(name) for name in subsets])]
    if len(gold) == 0:
        raise ValueError(f"The gold file has no rows for subset {subsets}")

    merged = gold.merge(predictions, on=key_names, how='left')
    usable = merged['__score'].notna() & np.isfinite(merged['__score'].fillna(0.0))
    match_ratio = float(usable.mean())
    errors = []
    if match_ratio < 1.0:
        errors.append(f"{int((~usable).sum())} of {len(merged)} gold rows have no usable prediction; they are left out of the metric and applied as a penalty ratio of {match_ratio:.2%}.")
    scored = merged[usable]
    if len(scored) == 0:
        return failed(f"No gold row has a usable prediction: check the key columns {list(key_columns)} and the score column '{score_column}'")

    def rows_of(name):
        return scored if name is None else scored[scored['__subset'] == str(name)]

    def labels_of(rows):
        labels = rows['__label'].to_numpy()
        if len(np.unique(labels)) < 2:
            raise ValueError("the scored rows must contain both classes")
        return labels

    def ks_of(rows):
        fpr, tpr, _ = roc_curve(labels_of(rows), rows['__score'].to_numpy())
        return float(np.max(tpr - fpr))

    try:
        if metric_name == 'auc':
            rows = rows_of(subsets[0] if subsets else None)
            value = float(roc_auc_score(labels_of(rows), rows['__score'].to_numpy()))
        elif metric_name == 'ks':
            value = ks_of(rows_of(subsets[0] if subsets else None))
        elif metric_name == 'ks_gap':
            value = abs(ks_of(rows_of(subsets[0])) - ks_of(rows_of(subsets[1])))
        else:
            reference = rows_of(subsets[0])['__score'].to_numpy()
            current = rows_of(subsets[1])['__score'].to_numpy()
            if len(reference) == 0 or len(current) == 0:
                raise ValueError("both subsets need predictions to compute PSI")
            edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))[1:-1]
            share = lambda values: np.bincount(np.searchsorted(edges, values, side='right'), minlength=len(edges) + 1) / len(values)
            expected, actual = np.clip(share(reference), 1e-6, None), np.clip(share(current), 1e-6, None)
            value = float(np.sum((actual - expected) * np.log(actual / expected)))
        if not np.isfinite(value):
            raise ValueError("the metric is not a finite number")
    except ValueError as e:
        return {'score': 0.0, 'errors': errors + [f"Failed to compute '{metric_name}': {e}"], 'meaning': meaning, 'value': None}

    normalized = max(0.0, min(1.0, (value - lower_bound) / (upper_bound - lower_bound)))
    return {'score': normalized * match_ratio, 'errors': errors, 'meaning': meaning, 'value': value}
