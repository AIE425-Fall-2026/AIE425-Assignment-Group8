# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""
Course: AIE425 – Intelligent Recommender Systems (Fall 2026–2027)
Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
Assigned Section: Section 2 – Part 1: User-Based Collaborative Filtering

CS1: When Similarity Becomes Misleading

File: cs1_ranking_reversal.py
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from utils.data_loader import get_split
from utils.target_users import select_target_users
from utils.similarity import (
    UserSimilarityEngine,
    build_neighborhoods,
)
from utils.prediction import (
    get_user_means,
    predict_pairs,
)
from utils.metrics import (
    compute_metrics,
    common_pair_metrics,
)
from utils import config as C


# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

K = 10

METHODS = (
    C.SIM_RAW_COSINE,
    C.SIM_MC_COSINE,
    C.SIM_PEARSON,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "results" / "section2_user_based_cs1"


# ---------------------------------------------------------
# 2. Load the existing fixed data split and target users
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("CS1 - WHEN SIMILARITY BECOMES MISLEADING")
    print("=" * 65)

    split = get_split()

    target_table = select_target_users(split)

    target_users = np.sort(
        target_table["user_idx"].to_numpy(dtype=int)
    )

    print(f"\nNumber of target users: {len(target_users)}")
    print("Target activity groups:")
    print(target_table["group"].value_counts().to_string())

    # -----------------------------------------------------
    # 3. Construct the training matrix
    # -----------------------------------------------------

    R_train = split.matrix("train")

    print(
        f"\nTraining matrix: "
        f"{R_train.shape[0]} users x {R_train.shape[1]} items"
    )

    # -----------------------------------------------------
    # 4. Select test pairs belonging to target users
    # -----------------------------------------------------

    test_u, test_i, test_r = split.pairs("test")

    target_mask = np.isin(test_u, target_users)

    test_u = test_u[target_mask]
    test_i = test_i[target_mask]
    test_r = test_r[target_mask]

    if len(test_r) == 0:
        raise RuntimeError("No test pairs found for target users.")

    print(f"Target-user test pairs: {len(test_r)}")

    # -----------------------------------------------------
    # 5. Compute the three similarity measures
    # -----------------------------------------------------

    print("\nComputing user similarities...")

    # Use default zero-based matrix row indices so neighborhoods and
    # predictions index R_train consistently without self-exclusion mismatch.
    engine = UserSimilarityEngine(R_train)

    similarity_results = engine.compute(
        R_targets=R_train[target_users],
        target_ids=target_users,
        methods=METHODS,
    )

    print("Similarity computation completed.")

    # -----------------------------------------------------
    # 6. Build top-10 neighborhoods
    # -----------------------------------------------------

    neighborhoods = {}

    for method in METHODS:

        neighborhoods[method] = build_neighborhoods(
            similarity_results[method],
            k=K,
        )

    print(f"Top-{K} neighborhoods constructed.")

    # -----------------------------------------------------
    # 7. Generate predictions using the same formula
    # -----------------------------------------------------

    means = get_user_means(R_train)

    prediction_results = {}

    prediction_arrays = {}

    print("\nGenerating predictions...")

    for method in METHODS:

        predictions = predict_pairs(
            R=R_train,
            means=means,
            test_u=test_u,
            test_i=test_i,
            test_r=test_r,
            neighborhoods=neighborhoods[method],
        )

        prediction_results[method] = predictions

        prediction_arrays[method] = (
            predictions["pred"].to_numpy(dtype=float)
        )

        predictions.to_csv(
            OUTPUT_DIR / f"predictions_{method}.csv",
            index=False,
        )

    print("Prediction generation completed.")

    # -----------------------------------------------------
    # 8. Calculate overall metrics
    # -----------------------------------------------------

    metric_rows = []

    for method in METHODS:

        metrics = compute_metrics(
            test_r,
            prediction_arrays[method],
        )

        metric_rows.append({
            "method": method,
            **metrics,
        })

    overall_metrics = pd.DataFrame(metric_rows)

    overall_metrics.to_csv(
        OUTPUT_DIR / "overall_metrics.csv",
        index=False,
    )

    # -----------------------------------------------------
    # 9. Compare methods on identical predicted pairs
    # -----------------------------------------------------

    common_metrics = common_pair_metrics(
        test_r,
        prediction_arrays,
    )

    common_metrics.to_csv(
        OUTPUT_DIR / "common_pair_metrics.csv",
        index=False,
    )

    # -----------------------------------------------------
    # 10. Save top-10 neighbor rankings
    # -----------------------------------------------------

    ranking_rows = []

    for method in METHODS:

        for target_idx in target_users:

            neighborhood = neighborhoods[method][int(target_idx)]

            for rank, (candidate_idx, similarity, n_common) in enumerate(
                zip(
                    neighborhood.ids,
                    neighborhood.sims,
                    neighborhood.n_common,
                ),
                start=1,
            ):

                ranking_rows.append({
                    "method": method,
                    "target_user_idx": int(target_idx),
                    "target_user_id": int(split.user_ids[target_idx]),
                    "rank": rank,
                    "neighbor_idx": int(candidate_idx),
                    "neighbor_user_id": int(split.user_ids[candidate_idx]),
                    "similarity": float(similarity),
                    "n_common": int(n_common),
                })

    rankings = pd.DataFrame(ranking_rows)

    rankings.to_csv(
        OUTPUT_DIR / "top10_neighbor_rankings.csv",
        index=False,
    )

    # -----------------------------------------------------
    # 11. Compare top-10 rankings between methods
    # -----------------------------------------------------

    comparison_rows = []

    for target_idx in target_users:

        target_idx = int(target_idx)

        user_rankings = {}

        for method in METHODS:

            user_rankings[method] = [
                int(x)
                for x in neighborhoods[method][target_idx].ids
            ]

        for method_a, method_b in combinations(METHODS, 2):

            list_a = user_rankings[method_a]
            list_b = user_rankings[method_b]

            overlap = len(set(list_a) & set(list_b))

            changed = list_a != list_b

            comparison_rows.append({
                "target_user_idx": target_idx,
                "target_user_id": int(split.user_ids[target_idx]),
                "method_a": method_a,
                "method_b": method_b,
                "overlap_count": overlap,
                "overlap_pct": overlap / K * 100,
                "replaced_neighbors": K - overlap,
                "ranking_changed": changed,
                "ranking_a": str(list_a),
                "ranking_b": str(list_b),
            })

    ranking_comparisons = pd.DataFrame(comparison_rows)

    ranking_comparisons.to_csv(
        OUTPUT_DIR / "ranking_comparisons.csv",
        index=False,
    )

    # -----------------------------------------------------
    # 12. Extract ranking-change cases
    # -----------------------------------------------------

    changed_cases = ranking_comparisons[
        ranking_comparisons["ranking_changed"]
    ].copy()

    changed_cases.to_csv(
        OUTPUT_DIR / "ranking_change_cases.csv",
        index=False,
    )

    # -----------------------------------------------------
    # 13. Extract detailed examples for report discussion
    # -----------------------------------------------------

    changed_users = sorted(
        changed_cases["target_user_idx"].unique()
    )

    selected_examples = changed_users[:2]

    detailed_rows = []

    for target_idx in selected_examples:

        for method in METHODS:

            neighborhood = neighborhoods[method][int(target_idx)]

            for rank, (neighbor_idx, similarity, n_common) in enumerate(
                zip(
                    neighborhood.ids,
                    neighborhood.sims,
                    neighborhood.n_common,
                ),
                start=1,
            ):

                detailed_rows.append({
                    "target_user_idx": int(target_idx),
                    "target_user_id": int(split.user_ids[target_idx]),
                    "method": method,
                    "rank": rank,
                    "neighbor_idx": int(neighbor_idx),
                    "neighbor_user_id": int(split.user_ids[neighbor_idx]),
                    "similarity": float(similarity),
                    "n_common": int(n_common),
                })

    detailed_examples = pd.DataFrame(detailed_rows)

    detailed_examples.to_csv(
        OUTPUT_DIR / "detailed_ranking_examples.csv",
        index=False,
    )

    # -----------------------------------------------------
    # 14. Save a concise experiment summary
    # -----------------------------------------------------

    summary = {
        "experiment": "CS1 - When Similarity Becomes Misleading",
        "n_target_users": int(len(target_users)),
        "n_test_pairs": int(len(test_r)),
        "neighborhood_size": K,
        "similarity_methods": list(METHODS),
        "n_changed_user_method_comparisons": int(
            len(changed_cases)
        ),
        "n_detailed_example_users": int(
            len(selected_examples)
        ),
    }

    pd.Series(summary).to_json(
        OUTPUT_DIR / "experiment_summary.json",
        indent=4,
    )

    # -----------------------------------------------------
    # 15. Display results
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("OVERALL METRICS")
    print("=" * 65)

    print(
        overall_metrics.round(4).to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("COMMON-PAIR METRICS")
    print("=" * 65)

    print(
        common_metrics.round(4).to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("RANKING COMPARISON")
    print("=" * 65)

    print(
        f"Changed user-method comparisons: "
        f"{len(changed_cases)}"
    )

    print(
        f"Target users with at least one changed ranking: "
        f"{len(changed_users)}"
    )

    print(
        f"Detailed example users saved: "
        f"{len(selected_examples)}"
    )

    print("\n" + "=" * 65)
    print("CS1 COMPLETED")
    print("=" * 65)

    print(f"\nResults saved in:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
