# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""
Course: AIE425 – Intelligent Recommender Systems
Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
Assigned Section: Section 3 – Part 1: Clustering Quality Versus Recommendation Quality

Common-pair evaluation

Reads the already-saved global/cluster prediction CSV. Does not rerun
similarity computation or alter any model settings.

Run from the project root:
    py -m section3_clustering_cf.kmeans.analyze_common_pairs
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "section3_cluster_vs_global_cf"
INPUT_FILE = RESULTS_DIR / "global_vs_cluster_predictions.csv"


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = actual - predicted
    return {
        "n_common_pairs": int(len(actual)),
        "mae": float(np.mean(np.abs(err))) if len(err) else None,
        "rmse": float(np.sqrt(np.mean(err ** 2))) if len(err) else None,
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing predictions file: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)
    required = {"user", "item", "actual", "pred", "method"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")

    methods = sorted(df["method"].dropna().unique().tolist())
    if set(methods) != {"global_cf", "cluster_restricted_cf"}:
        raise ValueError(f"Expected both CF methods, found: {methods}")

    # Each requested user-item pair must occur once per method.
    if df.duplicated(["method", "user", "item"]).any():
        raise ValueError("Duplicate method/user/item prediction rows detected.")

    wide = df.pivot(index=["user", "item"], columns="method", values="pred")
    actuals = (
        df.drop_duplicates(["user", "item"])
        .set_index(["user", "item"])["actual"]
        .reindex(wide.index)
    )

    global_pred = wide["global_cf"].to_numpy(dtype=float)
    cluster_pred = wide["cluster_restricted_cf"].to_numpy(dtype=float)
    actual = actuals.to_numpy(dtype=float)

    common = np.isfinite(global_pred) & np.isfinite(cluster_pred) & np.isfinite(actual)
    if not common.any():
        raise ValueError("No common successfully predicted pairs were found.")

    rows = []
    for method, pred in [
        ("global_cf", global_pred),
        ("cluster_restricted_cf", cluster_pred),
    ]:
        m = metrics(actual[common], pred[common])
        m["method"] = method
        m["n_requested_total"] = int(len(wide))
        m["n_common_pairs"] = int(common.sum())
        m["common_pair_coverage_pct"] = float(100.0 * common.sum() / len(wide))
        rows.append(m)

    result = pd.DataFrame(rows)[[
        "method", "n_requested_total", "n_common_pairs",
        "common_pair_coverage_pct", "mae", "rmse"
    ]]
    output = RESULTS_DIR / "global_vs_cluster_common_pair_metrics.csv"
    result.to_csv(output, index=False)

    # Save the actual common pairs so the comparison is auditable.
    common_pairs = pd.DataFrame({
        "user": wide.index.get_level_values("user")[common],
        "item": wide.index.get_level_values("item")[common],
        "actual": actual[common],
        "global_pred": global_pred[common],
        "cluster_restricted_pred": cluster_pred[common],
    })
    common_pairs.to_csv(RESULTS_DIR / "global_vs_cluster_common_pairs.csv", index=False)

    print("=" * 68)
    print("COMMON-PAIR EVALUATION")
    print("=" * 68)
    print(f"Requested pairs: {len(wide)}")
    print(f"Pairs predicted by both methods: {int(common.sum())}")
    print(f"Common-pair coverage: {100.0 * common.sum() / len(wide):.2f}%")
    print(result.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved: {output}")
    print(f"Saved common pair details: {RESULTS_DIR / 'global_vs_cluster_common_pairs.csv'}")


if __name__ == "__main__":
    main()
