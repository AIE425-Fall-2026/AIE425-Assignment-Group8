# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""
Course: AIE425 – Intelligent Recommender Systems (Fall 2026-2027)
Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
Assigned Section: Section 3 – Part 1: Clustering Quality Versus Recommendation Quality

Global vs Strict Cluster-Restricted User-Based CF

Run from project root:
    py -m section3_clustering_cf.kmeans.cluster_vs_global_cf

Uses the K-means assignment selected from Stage 1 (K=15 by the saved
experiment summary). Both methods use mean-centered cosine, beta=40,
and neighborhood size k=40. The same target users and test pairs are used.

Global CF compares each target against all training users.
Strict cluster-restricted CF compares each target only against users in
the same K-means cluster. Similarity computation is performed separately
within each cluster so comparison counts and runtime reflect the restriction.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from utils import config as C
from utils.data_loader import get_split
from utils.target_users import select_target_users
from utils.similarity import UserSimilarityEngine, build_neighborhoods
from utils.prediction import get_user_means, predict_pairs
from utils.metrics import compute_metrics, per_user_metrics


# ---------------------------------------------------------------------------
# Fixed comparison settings: keep identical between the two methods.
# ---------------------------------------------------------------------------
SIMILARITY_METHOD = C.SIM_MC_COSINE
BETA = 40
NEIGHBORHOOD_SIZE = 40
EXPECTED_CLUSTER_K = 15
CHUNK_SIZE = 10

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KMEANS_DIR = PROJECT_ROOT / "results" / "section3_kmeans"
OUTPUT_DIR = PROJECT_ROOT / "results" / "section3_cluster_vs_global_cf"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_selected_clusters(split):
    """Load Stage 1 cluster assignments and verify the selected K."""
    summary_path = KMEANS_DIR / "kmeans_experiment_summary.json"
    assignments_path = KMEANS_DIR / "cluster_assignments_all_k.csv"

    if not summary_path.exists() or not assignments_path.exists():
        raise FileNotFoundError(
            "Stage 1 K-means outputs are missing. Run "
            "'py -m section3_clustering_cf.kmeans.features_kmeans' first."
        )

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    selected_k = int(summary["recommended_k_for_followup_cf"])
    if selected_k != EXPECTED_CLUSTER_K:
        raise ValueError(
            f"Expected selected K={EXPECTED_CLUSTER_K}, but Stage 1 summary "
            f"records K={selected_k}. Review the clustering selection before "
            "running this comparison."
        )

    assignment = pd.read_csv(assignments_path, usecols=["user_idx", "user_id", f"cluster_k{selected_k}"])
    assignment = assignment.rename(columns={f"cluster_k{selected_k}": "cluster"})
    assignment["user_idx"] = assignment["user_idx"].astype(np.int64)
    assignment["user_id"] = assignment["user_id"].astype(np.int64)
    assignment["cluster"] = assignment["cluster"].astype(np.int32)

    if len(assignment) != split.n_users:
        raise ValueError(
            f"Cluster assignment rows ({len(assignment)}) do not match "
            f"the split's users ({split.n_users})."
        )
    expected_idx = np.arange(split.n_users, dtype=np.int64)
    if not np.array_equal(assignment["user_idx"].to_numpy(), expected_idx):
        assignment = assignment.sort_values("user_idx").reset_index(drop=True)
        if not np.array_equal(assignment["user_idx"].to_numpy(), expected_idx):
            raise ValueError("Cluster assignment user_idx values do not match split indexing.")
    if not np.array_equal(assignment["user_id"].to_numpy(), split.user_ids):
        raise ValueError("Original MovieLens user IDs do not match the fixed split.")

    return selected_k, assignment, summary


def get_target_test_pairs(split, target_users):
    """Return exactly the test pairs belonging to the fixed 30 target users."""
    target_ids = target_users["user_idx"].to_numpy(dtype=np.int64)
    test_u, test_i, test_r = split.pairs("test")
    keep = np.isin(test_u, target_ids)
    return target_ids, test_u[keep], test_i[keep], test_r[keep]


def build_global_neighborhoods(R_train, target_ids):
    """Compute global similarities and measure similarity and neighborhood stages separately."""
    engine = UserSimilarityEngine(R_train)
    build_seconds = float(engine.build_seconds)

    similarity_start = time.perf_counter()
    results = engine.compute(
        R_train[target_ids],
        target_ids,
        methods=(SIMILARITY_METHOD,),
        chunk=CHUNK_SIZE,
    )
    similarity_seconds = float(time.perf_counter() - similarity_start)

    sim_result = results[SIMILARITY_METHOD]
    neighborhood_start = time.perf_counter()
    neighborhoods = build_neighborhoods(
        sim_result, k=NEIGHBORHOOD_SIZE, beta=BETA
    )
    neighborhood_seconds = float(time.perf_counter() - neighborhood_start)

    comparisons = int(sim_result.n_pairs_attempted)
    overlap_comparisons = int(sim_result.n_pairs_with_overlap)
    return neighborhoods, {
        "engine_build_seconds": build_seconds,
        "similarity_seconds": similarity_seconds,
        "neighborhood_build_seconds": neighborhood_seconds,
        "total_similarity_seconds": float(build_seconds + similarity_seconds),
        "pairwise_comparisons": comparisons,
        "comparisons_with_overlap": overlap_comparisons,
    }


def build_cluster_restricted_neighborhoods(R_train, target_ids, labels):
    """
    Compute similarities independently inside each cluster.

    UserSimilarityEngine receives local cluster rows but `user_ids=member_ids`
    preserves global contiguous row IDs in its similarity result. Thus
    neighborhoods remain compatible with predictions against the full R_train.

    Timing convention: engine construction and similarity computation are
    measured separately. Neighborhood construction is reported separately and
    excluded from total_similarity_seconds for both methods.
    """
    neighborhoods = {}
    cluster_records = []
    total_build = 0.0
    total_similarity = 0.0
    total_neighborhood = 0.0
    total_comparisons = 0
    total_overlap = 0

    target_labels = labels[target_ids]
    for cluster_id in np.unique(target_labels):
        cluster_targets = target_ids[target_labels == cluster_id]
        member_ids = np.flatnonzero(labels == cluster_id)

        if len(member_ids) <= 1:
            cluster_records.append({
                "cluster": int(cluster_id),
                "n_cluster_users": int(len(member_ids)),
                "n_target_users": int(len(cluster_targets)),
                "pairwise_comparisons": 0,
                "comparisons_with_overlap": 0,
                "engine_build_seconds": 0.0,
                "similarity_seconds": 0.0,
                "neighborhood_build_seconds": 0.0,
                "status": "skipped_singleton_cluster",
            })
            continue

        R_cluster = R_train[member_ids]
        engine = UserSimilarityEngine(R_cluster, user_ids=member_ids)
        build_seconds = float(engine.build_seconds)

        similarity_start = time.perf_counter()
        results = engine.compute(
            R_train[cluster_targets],
            cluster_targets,
            methods=(SIMILARITY_METHOD,),
            chunk=CHUNK_SIZE,
        )
        similarity_seconds = float(time.perf_counter() - similarity_start)
        sim_result = results[SIMILARITY_METHOD]

        neighborhood_start = time.perf_counter()
        cluster_neighborhoods = build_neighborhoods(
            sim_result, k=NEIGHBORHOOD_SIZE, beta=BETA
        )
        neighborhood_seconds = float(time.perf_counter() - neighborhood_start)
        neighborhoods.update(cluster_neighborhoods)

        comparisons = int(sim_result.n_pairs_attempted)
        overlap = int(sim_result.n_pairs_with_overlap)
        total_build += build_seconds
        total_similarity += similarity_seconds
        total_neighborhood += neighborhood_seconds
        total_comparisons += comparisons
        total_overlap += overlap

        cluster_records.append({
            "cluster": int(cluster_id),
            "n_cluster_users": int(len(member_ids)),
            "n_target_users": int(len(cluster_targets)),
            "pairwise_comparisons": comparisons,
            "comparisons_with_overlap": overlap,
            "engine_build_seconds": build_seconds,
            "similarity_seconds": similarity_seconds,
            "neighborhood_build_seconds": neighborhood_seconds,
            "status": "completed",
        })

    expected_target_count = len(target_ids)
    if len(neighborhoods) != expected_target_count:
        missing = sorted(set(target_ids.tolist()) - set(neighborhoods))
        raise RuntimeError(
            f"Cluster-restricted neighborhoods missing {len(missing)} targets: "
            f"{missing[:10]}"
        )

    return neighborhoods, pd.DataFrame(cluster_records), {
        "engine_build_seconds": float(total_build),
        "similarity_seconds": float(total_similarity),
        "neighborhood_build_seconds": float(total_neighborhood),
        "total_similarity_seconds": float(total_build + total_similarity),
        "pairwise_comparisons": int(total_comparisons),
        "comparisons_with_overlap": int(total_overlap),
    }


def evaluate_predictions(method_name, R_train, means, test_u, test_i, test_r, neighborhoods):
    """Predict the identical test pairs and calculate requested metrics."""
    t0 = time.perf_counter()
    pred_df = predict_pairs(
        R_train, means, test_u, test_i, test_r, neighborhoods, clip=False
    )
    prediction_seconds = time.perf_counter() - t0

    metric = compute_metrics(pred_df["actual"].to_numpy(), pred_df["pred"].to_numpy())
    metric.update({
        "method": method_name,
        "prediction_seconds": float(prediction_seconds),
        "mean_neighbors_listed": float(pred_df["n_list"].mean()) if len(pred_df) else np.nan,
        "mean_neighbors_used": float(pred_df["n_used"].mean()) if len(pred_df) else np.nan,
    })

    per_user = per_user_metrics(
        pred_df["user"].to_numpy(),
        pred_df["actual"].to_numpy(),
        pred_df["pred"].to_numpy(),
    )
    per_user["method"] = method_name

    exported = pred_df.copy()
    exported["method"] = method_name
    return metric, per_user, exported


def main():
    overall_start = time.perf_counter()

    print("=" * 72)
    print("SECTION 3 PART 1 - GLOBAL VS CLUSTER-RESTRICTED USER-BASED CF")
    print("=" * 72)
    print(f"Similarity: {SIMILARITY_METHOD}")
    print(f"Significance discount beta: {BETA}")
    print(f"Neighborhood size (maximum k): {NEIGHBORHOOD_SIZE}")

    split = get_split(force=False)
    selected_k, assignment, kmeans_summary = load_selected_clusters(split)
    labels = assignment["cluster"].to_numpy(dtype=np.int32)

    target_users = select_target_users(split, force=False)
    target_ids, test_u, test_i, test_r = get_target_test_pairs(split, target_users)

    if len(target_ids) != 30:
        raise ValueError(f"Expected 30 fixed target users, found {len(target_ids)}.")
    if len(test_u) == 0:
        raise ValueError("No target-user test pairs were found.")

    print(f"\nFixed split: {split.n_users:,} users x {split.n_items:,} items")
    print(f"Selected K-means clusters: {selected_k}")
    print(f"Target users: {len(target_ids)}")
    print(f"Identical target-user test pairs: {len(test_u)}")
    print("\nCluster sizes:")
    print(assignment.groupby("cluster").size().rename("users").to_string())

    R_train = split.matrix("train")
    means = get_user_means(R_train)

    # Method 1: global user-based CF.
    print("\n" + "-" * 72)
    print("METHOD 1 - GLOBAL USER-BASED CF")
    print("-" * 72)
    global_neighborhoods, global_cost = build_global_neighborhoods(
        R_train, target_ids
    )
    global_metric, global_per_user, global_predictions = evaluate_predictions(
        "global_cf", R_train, means, test_u, test_i, test_r, global_neighborhoods
    )
    print(
        f"Predicted {global_metric['n_predicted']}/{global_metric['n_requested']} | "
        f"coverage={global_metric['coverage_pct']:.2f}% | "
        f"MAE={global_metric['mae']:.4f} | RMSE={global_metric['rmse']:.4f}"
    )

    # Method 2: strict cluster-restricted user-based CF.
    print("\n" + "-" * 72)
    print("METHOD 2 - STRICT CLUSTER-RESTRICTED USER-BASED CF")
    print("-" * 72)
    cluster_neighborhoods, cluster_costs, cluster_cost = (
        build_cluster_restricted_neighborhoods(R_train, target_ids, labels)
    )
    cluster_metric, cluster_per_user, cluster_predictions = evaluate_predictions(
        "cluster_restricted_cf", R_train, means, test_u, test_i, test_r,
        cluster_neighborhoods
    )
    print(
        f"Predicted {cluster_metric['n_predicted']}/{cluster_metric['n_requested']} | "
        f"coverage={cluster_metric['coverage_pct']:.2f}% | "
        f"MAE={cluster_metric['mae']:.4f} | RMSE={cluster_metric['rmse']:.4f}"
    )

    metrics = pd.DataFrame([global_metric, cluster_metric])
    predictions = pd.concat([global_predictions, cluster_predictions], ignore_index=True)
    per_user = pd.concat([global_per_user, cluster_per_user], ignore_index=True)

    global_pairs = global_cost["pairwise_comparisons"]
    cluster_pairs = cluster_cost["pairwise_comparisons"]
    comparison_reduction_pct = (
        100.0 * (1.0 - cluster_pairs / global_pairs) if global_pairs else np.nan
    )

    global_total = global_cost["total_similarity_seconds"]
    cluster_total = cluster_cost["total_similarity_seconds"]
    measured_similarity_speedup = (
        global_total / cluster_total if cluster_total > 0 else np.nan
    )

    # Add computational evidence to the metrics table for easy reporting.
    metrics["similarity_pairwise_comparisons"] = [
        global_pairs, cluster_pairs
    ]
    metrics["similarity_engine_build_seconds"] = [
        global_cost["engine_build_seconds"], cluster_cost["engine_build_seconds"]
    ]
    metrics["similarity_computation_seconds"] = [
        global_cost["similarity_seconds"], cluster_cost["similarity_seconds"]
    ]
    metrics["similarity_total_seconds"] = [global_total, cluster_total]
    metrics["neighborhood_build_seconds"] = [
        global_cost["neighborhood_build_seconds"],
        cluster_cost["neighborhood_build_seconds"],
    ]

    # Save all results with full precision.
    metrics_path = OUTPUT_DIR / "global_vs_cluster_metrics.csv"
    predictions_path = OUTPUT_DIR / "global_vs_cluster_predictions.csv"
    per_user_path = OUTPUT_DIR / "global_vs_cluster_per_user_metrics.csv"
    cluster_cost_path = OUTPUT_DIR / "cluster_computation_details.csv"
    target_path = OUTPUT_DIR / "target_users_with_clusters.csv"

    metrics.to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    per_user.to_csv(per_user_path, index=False)
    cluster_costs.to_csv(cluster_cost_path, index=False)

    target_export = target_users.merge(
        assignment[["user_idx", "cluster"]], on="user_idx", how="left"
    )
    target_export.to_csv(target_path, index=False)

    summary = {
        "experiment": "Section 3 Part 1 - Global vs Strict Cluster-Restricted User-Based CF",
        "selected_kmeans_k": int(selected_k),
        "similarity_method": SIMILARITY_METHOD,
        "significance_discount_beta": BETA,
        "neighborhood_size_maximum_k": NEIGHBORHOOD_SIZE,
        "prediction_formula": "mean-centered neighborhood CF",
        "target_users": int(len(target_ids)),
        "test_pairs": int(len(test_u)),
        "same_target_users_and_test_pairs": True,
        "global": {
            **global_cost,
            "n_predicted": int(global_metric["n_predicted"]),
            "coverage_pct": float(global_metric["coverage_pct"]),
            "mae": float(global_metric["mae"]),
            "rmse": float(global_metric["rmse"]),
            "prediction_seconds": float(global_metric["prediction_seconds"]),
        },
        "cluster_restricted": {
            **cluster_cost,
            "n_predicted": int(cluster_metric["n_predicted"]),
            "coverage_pct": float(cluster_metric["coverage_pct"]),
            "mae": float(cluster_metric["mae"]),
            "rmse": float(cluster_metric["rmse"]),
            "prediction_seconds": float(cluster_metric["prediction_seconds"]),
        },
        "comparison": {
            "pairwise_comparison_reduction_pct": float(comparison_reduction_pct),
            "measured_similarity_time_speedup_global_over_cluster": float(measured_similarity_speedup),
            "mae_change_cluster_minus_global": float(cluster_metric["mae"] - global_metric["mae"]),
            "rmse_change_cluster_minus_global": float(cluster_metric["rmse"] - global_metric["rmse"]),
            "coverage_change_percentage_points_cluster_minus_global": float(
                cluster_metric["coverage_pct"] - global_metric["coverage_pct"]
            ),
        },
        "methodology_notes": [
            "K-means features and labels were generated from the fixed training partition only.",
            "Global and cluster-restricted CF use identical target users and test pairs.",
            "Both methods use the same mean-centered cosine similarity, beta, and maximum neighborhood size.",
            "Strict cluster-restricted similarity is computed only among users assigned to the same cluster.",
            "Prediction uses the full training matrix for target and neighbor means and observed neighbor ratings.",
            "MAE and RMSE are computed only for successfully predicted pairs; coverage is reported separately.",
            "Similarity runtime is engine construction plus similarity computation; neighborhood construction is timed separately and excluded from similarity_total_seconds for both methods.",
            "Runtime is measured on this execution environment and may vary between runs.",
        ],
        "source_kmeans_recommendation": kmeans_summary.get("recommendation_rule"),
        "output_files": [
            metrics_path.name, predictions_path.name, per_user_path.name,
            cluster_cost_path.name, target_path.name,
        ],
        "elapsed_seconds": float(time.perf_counter() - overall_start),
    }

    summary_path = OUTPUT_DIR / "cluster_vs_global_experiment_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    print("\n" + "=" * 72)
    print("FINAL GLOBAL VS CLUSTER-RESTRICTED COMPARISON")
    print("=" * 72)
    display_cols = [
        "method", "n_requested", "n_predicted", "coverage_pct",
        "mae", "rmse", "similarity_pairwise_comparisons",
        "similarity_total_seconds", "prediction_seconds"
    ]
    print(metrics[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nPairwise comparison reduction: {comparison_reduction_pct:.2f}%")
    print(f"Measured similarity-time speedup (global / cluster): {measured_similarity_speedup:.3f}x")
    print(f"\nResults saved in: {OUTPUT_DIR.resolve()}")
    print(f"Summary: {summary_path}")
    print(f"Total elapsed: {time.perf_counter() - overall_start:.2f}s")


if __name__ == "__main__":
    main()
