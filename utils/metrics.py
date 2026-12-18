# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""Evaluation metrics for recommendation experiments."""

import numpy as np
import pandas as pd


def compute_metrics(actual, predicted):
    """
    Calculate MAE, RMSE and prediction coverage.

    MAE and RMSE use successfully predicted pairs only.
    Coverage uses all requested pairs.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted arrays must have equal lengths.")

    valid = np.isfinite(predicted)

    n_requested = len(actual)
    n_predicted = int(valid.sum())

    if n_predicted > 0:

        errors = actual[valid] - predicted[valid]

        mae = float(np.mean(np.abs(errors)))

        rmse = float(
            np.sqrt(np.mean(errors ** 2))
        )

    else:
        mae = np.nan
        rmse = np.nan

    coverage = (
        100 * n_predicted / n_requested
        if n_requested > 0
        else np.nan
    )

    return {
        "n_requested": n_requested,
        "n_predicted": n_predicted,
        "coverage_pct": coverage,
        "mae": mae,
        "rmse": rmse,
    }


def per_user_metrics(users, actual, predicted):

    data = pd.DataFrame({
        "user": users,
        "actual": actual,
        "predicted": predicted,
    })

    results = []

    for user, group in data.groupby("user"):

        metrics = compute_metrics(
            group["actual"],
            group["predicted"],
        )

        metrics["user"] = user

        results.append(metrics)

    return pd.DataFrame(results)


def common_pair_metrics(actual, predictions):
    """
    Compare methods on the same pairs predicted by every method.

    predictions must be a dictionary:
        method_name -> prediction array
    """

    actual = np.asarray(actual, dtype=float)

    common = np.ones(
        len(actual),
        dtype=bool,
    )

    for predicted in predictions.values():

        common &= np.isfinite(
            np.asarray(predicted, dtype=float)
        )

    rows = []

    for method, predicted in predictions.items():

        predicted = np.asarray(
            predicted,
            dtype=float,
        )

        metrics = compute_metrics(
            actual[common],
            predicted[common],
        )

        rows.append({
            "method": method,
            "n_common_pairs": int(common.sum()),
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
        })

    return pd.DataFrame(rows)


def error_change_table(
    users,
    items,
    actual,
    before,
    after,
):
    """
    Compare prediction errors for two configurations.

    Negative delta_abs_error means improvement.
    Positive delta_abs_error means worsening.
    """

    actual = np.asarray(actual, dtype=float)
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)

    valid = (
        np.isfinite(before)
        & np.isfinite(after)
    )

    result = pd.DataFrame({
        "user": np.asarray(users)[valid],
        "item": np.asarray(items)[valid],
        "actual": actual[valid],
        "prediction_before": before[valid],
        "prediction_after": after[valid],
    })

    result["absolute_error_before"] = np.abs(
        result["actual"] - result["prediction_before"]
    )

    result["absolute_error_after"] = np.abs(
        result["actual"] - result["prediction_after"]
    )

    result["delta_abs_error"] = (
        result["absolute_error_after"]
        - result["absolute_error_before"]
    )

    return result