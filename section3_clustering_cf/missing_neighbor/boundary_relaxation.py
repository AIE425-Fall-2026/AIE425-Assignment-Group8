# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121


"""
AIE425 - Intelligent Recommender Systems
Section 3 - Part 2: Boundary Relaxation Experiment

Run from project root:
    py -m section3_clustering_cf.missing_neighbor.boundary_relaxation

Protocol:
1. Tune q (external clusters) and L (maximum external neighbors)
   using SUBTRAIN for fitting and VALIDATION for evaluation.
2. Select one configuration using validation MAE, subject to
   coverage >= strict-cluster validation coverage when possible.
3. Refit features, scaler and K-means using TRAIN only.
4. Evaluate Global, Strict and Boundary-Relaxed CF on TEST once.

The existing shared similarity, prediction and metric utilities are used.
No shared utility or previous experiment file is modified.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from utils import config as C
from utils.data_loader import get_split, user_stats
from utils.target_users import select_target_users
from utils.similarity import (
    UserSimilarityEngine,
    Neighborhood,
    apply_discount,
    rank_positions,
)
from utils.prediction import get_user_means, predict_pairs
from utils.metrics import compute_metrics, per_user_metrics


# ---------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------

SIMILARITY_METHOD = C.SIM_MC_COSINE
BETA = 40
NEIGHBORHOOD_SIZE = 40
EXPECTED_K = 15
CHUNK_SIZE = 10

EXTERNAL_CLUSTER_COUNTS = (1, 2, 3)
EXTERNAL_NEIGHBOR_LIMITS = (5, 10, 20)

KMEANS_SEED = int(C.SEED)
KMEANS_N_INIT = 10
KMEANS_MAX_ITER = 300

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "section3_boundary_relaxation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def json_safe(value):
    """Convert NumPy values and non-finite floats to JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    return value


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_safe(data), f, indent=2, allow_nan=False)


def get_features_and_clusters(R_fit, expected_users):
    """
    Calculate the same three features used in Part 1, but only from R_fit.

    R_fit is SUBTRAIN during validation and TRAIN during final testing.
    """
    feature_start = time.perf_counter()

    stats = user_stats(R_fit)

    counts = np.asarray(stats["count"], dtype=np.int64)
    means = np.asarray(stats["mean"], dtype=float)
    stds = np.asarray(stats["std"], dtype=float)

    features = np.column_stack([
        means,
        np.log1p(counts.astype(float)),
        stds,
    ])

    if features.shape != (expected_users, 3):
        raise ValueError(
            f"Unexpected feature shape: {features.shape}"
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "Non-finite user features found. "
            "Inspect the selected training partition."
        )

    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    if not np.isfinite(X).all():
        raise ValueError("Non-finite standardized features found.")

    feature_seconds = time.perf_counter() - feature_start

    kmeans_start = time.perf_counter()

    model = KMeans(
        n_clusters=EXPECTED_K,
        random_state=KMEANS_SEED,
        n_init=KMEANS_N_INIT,
        max_iter=KMEANS_MAX_ITER,
        algorithm="lloyd",
    )

    labels = model.fit_predict(X).astype(np.int32)

    kmeans_seconds = time.perf_counter() - kmeans_start

    if len(labels) != expected_users:
        raise RuntimeError("K-means did not assign every user.")

    if len(np.unique(labels)) != EXPECTED_K:
        raise RuntimeError(
            "K-means produced fewer clusters than expected."
        )

    return {
        "features": features,
        "X": X,
        "scaler": scaler,
        "model": model,
        "labels": labels,
        "feature_seconds": float(feature_seconds),
        "kmeans_seconds": float(kmeans_seconds),
    }


def get_nearest_clusters(model):
    """
    Rank other clusters by Euclidean distance between K-means centroids.

    Returns:
        dict: cluster_id -> ordered list of other cluster IDs.
    """
    centers = np.asarray(model.cluster_centers_, dtype=float)
    cluster_ids = np.arange(len(centers), dtype=np.int32)

    result = {}

    for cluster_id in cluster_ids:
        distances = np.linalg.norm(
            centers - centers[cluster_id],
            axis=1,
        )

        other = cluster_ids[cluster_ids != cluster_id]

        order = np.lexsort((
            other,
            distances[other],
        ))

        result[int(cluster_id)] = other[order].astype(np.int32)

    return result


def get_partition_pairs(split, partition, target_ids):
    """Return only pairs belonging to the fixed target-user cohort."""
    users, items, ratings = split.pairs(partition)

    keep = np.isin(users, target_ids)

    return (
        users[keep].astype(np.int64),
        items[keep].astype(np.int64),
        ratings[keep].astype(float),
    )


# ---------------------------------------------------------------------
# Similarity computation
# ---------------------------------------------------------------------

def compute_candidate_results(
    R,
    target_ids,
    labels,
    nearest_clusters,
    q,
):
    """
    Compute similarities for each target cluster against its candidate pool.

    q=0: strict same-cluster candidates.
    q>0: same cluster plus q nearest external clusters.

    Similarities are computed once for each q. Different external-neighbor
    limits L reuse these same similarity results.
    """
    neighborhoods_data = {}
    records = []

    total_build = 0.0
    total_similarity = 0.0
    total_comparisons = 0
    total_overlap = 0

    target_labels = labels[target_ids]

    for target_cluster in np.unique(target_labels):

        cluster_targets = target_ids[
            target_labels == target_cluster
        ]

        external = nearest_clusters[int(target_cluster)][:q]

        allowed_clusters = np.concatenate([
            np.array([target_cluster], dtype=np.int32),
            external,
        ])

        candidate_ids = np.flatnonzero(
            np.isin(labels, allowed_clusters)
        ).astype(np.int64)

        if len(candidate_ids) == 0:
            raise RuntimeError("Candidate pool is empty.")

        R_candidates = R[candidate_ids]

        engine = UserSimilarityEngine(
            R_candidates,
            user_ids=candidate_ids,
        )

        build_seconds = float(engine.build_seconds)

        similarity_start = time.perf_counter()

        result_dict = engine.compute(
            R[cluster_targets],
            cluster_targets,
            methods=(SIMILARITY_METHOD,),
            chunk=CHUNK_SIZE,
        )

        similarity_seconds = float(
            time.perf_counter() - similarity_start
        )

        result = result_dict[SIMILARITY_METHOD]

        comparisons = int(result.n_pairs_attempted)
        overlap = int(result.n_pairs_with_overlap)

        total_build += build_seconds
        total_similarity += similarity_seconds
        total_comparisons += comparisons
        total_overlap += overlap

        neighborhoods_data[int(target_cluster)] = {
            "result": result,
            "external_clusters": external.astype(np.int32),
            "candidate_count": int(len(candidate_ids)),
        }

        records.append({
            "q": int(q),
            "target_cluster": int(target_cluster),
            "target_users": int(len(cluster_targets)),
            "candidate_users": int(len(candidate_ids)),
            "external_clusters": ",".join(
                str(int(x)) for x in external
            ),
            "pairwise_comparisons": comparisons,
            "comparisons_with_overlap": overlap,
            "engine_build_seconds": build_seconds,
            "similarity_seconds": similarity_seconds,
        })

    if sum(
        len(v["result"].target_ids)
        for v in neighborhoods_data.values()
    ) != len(target_ids):
        raise RuntimeError(
            "Some target users are missing from similarity results."
        )

    cost = {
        "engine_build_seconds": float(total_build),
        "similarity_seconds": float(total_similarity),
        "similarity_total_seconds": float(
            total_build + total_similarity
        ),
        "pairwise_comparisons": int(total_comparisons),
        "comparisons_with_overlap": int(total_overlap),
    }

    return neighborhoods_data, pd.DataFrame(records), cost


def build_relaxed_neighborhoods(
    neighborhoods_data,
    labels,
    q,
    external_limit,
):
    """
    Build neighborhoods with at most external_limit external neighbors.

    Selection rule:
    1. Keep all eligible positive internal candidates.
    2. Keep the top external_limit eligible positive external candidates.
    3. Rank the combined candidates by discounted similarity.
    4. Retain at most NEIGHBORHOOD_SIZE candidates.

    External candidates can displace weaker internal candidates.
    """
    neighborhoods = {}
    details = []

    neighborhood_start = time.perf_counter()

    for target_cluster, data in neighborhoods_data.items():

        result = data["result"]

        for row, user_id in enumerate(result.target_ids):

            original = result.sim[row]

            discounted = apply_discount(
                original,
                result.n_common[row],
                BETA,
            )

            positions = rank_positions(
                discounted,
                result.cand_ids,
                max(1, len(result.cand_ids)),
            )

            candidate_ids = result.cand_ids[positions]
            candidate_sims = discounted[positions]
            candidate_original = original[positions]
            candidate_common = result.n_common[row, positions]

            is_external = labels[candidate_ids] != target_cluster

            internal_positions = np.flatnonzero(~is_external)
            external_positions = np.flatnonzero(is_external)

            # rank_positions already sorted all candidates by similarity.
            selected_external = external_positions[:external_limit]

            combined_positions = np.concatenate([
                internal_positions,
                selected_external,
            ])

            # Deterministic global ordering:
            # descending discounted similarity, then ascending user index.
            order = np.lexsort((
                candidate_ids[combined_positions],
                -candidate_sims[combined_positions],
            ))

            selected = combined_positions[order][
                :NEIGHBORHOOD_SIZE
            ]

            selected_ids = candidate_ids[selected]
            selected_sims = candidate_sims[selected]
            selected_original = candidate_original[selected]
            selected_common = candidate_common[selected]

            if len(np.unique(selected_ids)) != len(selected_ids):
                raise RuntimeError("Duplicate neighbors detected.")

            if np.any(selected_ids == int(user_id)):
                raise RuntimeError("A target user entered its own neighborhood.")

            external_count = int(
                np.sum(labels[selected_ids] != target_cluster)
            )

            if external_count > external_limit:
                raise RuntimeError(
                    "External-neighbor cap was exceeded."
                )

            neighborhoods[int(user_id)] = Neighborhood(
                ids=selected_ids.astype(np.int64),
                sims=selected_sims.astype(float),
                orig_sims=selected_original.astype(float),
                n_common=selected_common.astype(np.int32),
            )

            details.append({
                "user_idx": int(user_id),
                "cluster": int(target_cluster),
                "q": int(q),
                "max_external_neighbors": int(external_limit),
                "neighbors_listed": int(len(selected_ids)),
                "internal_neighbors": int(
                    len(selected_ids) - external_count
                ),
                "external_neighbors": external_count,
            })

    neighborhood_seconds = float(
        time.perf_counter() - neighborhood_start
    )

    return (
        neighborhoods,
        pd.DataFrame(details),
        neighborhood_seconds,
    )


def build_global_neighborhoods(R, target_ids):
    """Global CF baseline using the existing shared similarity engine."""
    build_start = time.perf_counter()

    engine = UserSimilarityEngine(R)

    build_seconds = float(engine.build_seconds)

    similarity_start = time.perf_counter()

    result = engine.compute(
        R[target_ids],
        target_ids,
        methods=(SIMILARITY_METHOD,),
        chunk=CHUNK_SIZE,
    )[SIMILARITY_METHOD]

    similarity_seconds = float(
        time.perf_counter() - similarity_start
    )

    neighborhood_start = time.perf_counter()

    from utils.similarity import build_neighborhoods

    neighborhoods = build_neighborhoods(
        result,
        k=NEIGHBORHOOD_SIZE,
        beta=BETA,
    )

    neighborhood_seconds = float(
        time.perf_counter() - neighborhood_start
    )

    cost = {
        "engine_build_seconds": build_seconds,
        "similarity_seconds": similarity_seconds,
        "similarity_total_seconds": (
            build_seconds + similarity_seconds
        ),
        "neighborhood_build_seconds": neighborhood_seconds,
        "pairwise_comparisons": int(result.n_pairs_attempted),
        "comparisons_with_overlap": int(
            result.n_pairs_with_overlap
        ),
    }

    return neighborhoods, cost


# ---------------------------------------------------------------------
# Prediction and evaluation
# ---------------------------------------------------------------------

def evaluate_method(
    method,
    R,
    means,
    test_u,
    test_i,
    test_r,
    neighborhoods,
):
    """Evaluate one method on the exact same requested user-item pairs."""
    prediction_start = time.perf_counter()

    predictions = predict_pairs(
        R,
        means,
        test_u,
        test_i,
        test_r,
        neighborhoods,
        clip=False,
    )

    prediction_seconds = float(
        time.perf_counter() - prediction_start
    )

    metric = compute_metrics(
        predictions["actual"].to_numpy(),
        predictions["pred"].to_numpy(),
    )

    metric.update({
        "method": method,
        "prediction_seconds": prediction_seconds,
        "mean_neighbors_listed": float(
            predictions["n_list"].mean()
        ) if len(predictions) else np.nan,
        "mean_neighbors_used": float(
            predictions["n_used"].mean()
        ) if len(predictions) else np.nan,
    })

    per_user = per_user_metrics(
        predictions["user"].to_numpy(),
        predictions["actual"].to_numpy(),
        predictions["pred"].to_numpy(),
    )

    per_user["method"] = method

    predictions = predictions.copy()
    predictions["method"] = method

    return metric, per_user, predictions


def evaluate_configuration(
    name,
    R,
    means,
    eval_u,
    eval_i,
    eval_r,
    neighborhoods,
    cost,
):
    metric, per_user, predictions = evaluate_method(
        name,
        R,
        means,
        eval_u,
        eval_i,
        eval_r,
        neighborhoods,
    )

    metric.update({
        "similarity_engine_build_seconds": cost["engine_build_seconds"],
        "similarity_computation_seconds": cost["similarity_seconds"],
        "similarity_total_seconds": cost["similarity_total_seconds"],
        "neighborhood_build_seconds": cost.get(
            "neighborhood_build_seconds", np.nan
        ),
        "similarity_pairwise_comparisons": cost[
            "pairwise_comparisons"
        ],
        "comparisons_with_overlap": cost[
            "comparisons_with_overlap"
        ],
    })

    return metric, per_user, predictions


def common_pair_comparison(predictions):
    """
    Compare all methods on the intersection of successfully predicted pairs.
    """
    pivot = predictions.pivot_table(
        index=["user", "item"],
        columns="method",
        values="pred",
        aggfunc="first",
    )

    actual = predictions.drop_duplicates(
        subset=["user", "item"]
    ).set_index(["user", "item"])["actual"]

    required = [
        "global_cf",
        "strict_cf",
        "boundary_relaxed_cf",
    ]

    common = pivot.dropna(subset=required)

    if common.empty:
        return pd.DataFrame(), 0

    actual_common = actual.loc[common.index].to_numpy()

    rows = []

    for method in required:
        metric = compute_metrics(
            actual_common,
            common[method].to_numpy(),
        )

        metric["method"] = method
        rows.append(metric)

    return pd.DataFrame(rows), int(len(common))


# ---------------------------------------------------------------------
# Validation experiment
# ---------------------------------------------------------------------

def run_validation(split, target_ids):
    print("\n" + "=" * 72)
    print("PHASE 1 - VALIDATION PARAMETER SELECTION")
    print("=" * 72)

    R_val_fit = split.matrix("subtrain")

    val_u, val_i, val_r = get_partition_pairs(
        split,
        "val",
        target_ids,
    )

    if len(val_u) == 0:
        raise RuntimeError("No validation pairs for target users.")

    print(f"Subtrain matrix: {R_val_fit.shape}")
    print(f"Validation pairs: {len(val_u):,}")

    cluster_data = get_features_and_clusters(
        R_val_fit,
        split.n_users,
    )

    labels = cluster_data["labels"]
    model = cluster_data["model"]

    nearest = get_nearest_clusters(model)

    means = get_user_means(R_val_fit)

    # Global validation baseline.
    print("\nComputing Global CF validation baseline...")

    global_nb, global_cost = build_global_neighborhoods(
        R_val_fit,
        target_ids,
    )

    global_metric, _, global_predictions = evaluate_configuration(
        "global_cf",
        R_val_fit,
        means,
        val_u,
        val_i,
        val_r,
        global_nb,
        global_cost,
    )

    # Strict validation baseline (q=0).
    print("Computing Strict CF validation baseline...")

    strict_data, strict_cluster_costs, strict_cost = (
        compute_candidate_results(
            R_val_fit,
            target_ids,
            labels,
            nearest,
            q=0,
        )
    )

    strict_nb, strict_details, strict_neighborhood_seconds = (
        build_relaxed_neighborhoods(
            strict_data,
            labels,
            q=0,
            external_limit=0,
        )
    )

    strict_cost["neighborhood_build_seconds"] = (
        strict_neighborhood_seconds
    )

    strict_metric, _, strict_predictions = evaluate_configuration(
        "strict_cf",
        R_val_fit,
        means,
        val_u,
        val_i,
        val_r,
        strict_nb,
        strict_cost,
    )

    validation_rows = [
        global_metric,
        strict_metric,
    ]

    prediction_frames = [
        global_predictions,
        strict_predictions,
    ]

    cluster_cost_frames = [
        strict_cluster_costs,
    ]

    detail_frames = [
        strict_details,
    ]

    # Relaxed configurations.
    for q in EXTERNAL_CLUSTER_COUNTS:

        print(f"\nComputing candidate similarities for q={q}...")

        candidate_data, cluster_costs, candidate_cost = (
            compute_candidate_results(
                R_val_fit,
                target_ids,
                labels,
                nearest,
                q=q,
            )
        )

        cluster_cost_frames.append(cluster_costs)

        for L in EXTERNAL_NEIGHBOR_LIMITS:

            print(f"  Evaluating q={q}, L={L}...")

            neighborhoods, details, neighborhood_seconds = (
                build_relaxed_neighborhoods(
                    candidate_data,
                    labels,
                    q=q,
                    external_limit=L,
                )
            )

            cost = dict(candidate_cost)
            cost["neighborhood_build_seconds"] = (
                neighborhood_seconds
            )

            name = f"relaxed_q{q}_L{L}"

            metric, _, predictions = evaluate_configuration(
                name,
                R_val_fit,
                means,
                val_u,
                val_i,
                val_r,
                neighborhoods,
                cost,
            )

            metric["q"] = int(q)
            metric["L"] = int(L)

            validation_rows.append(metric)

            predictions["q"] = int(q)
            predictions["L"] = int(L)

            prediction_frames.append(predictions)

            details["method"] = name
            detail_frames.append(details)

    grid = pd.DataFrame(validation_rows)

    strict_coverage = float(strict_metric["coverage_pct"])

    relaxed = grid[
        grid["method"].str.startswith("relaxed_")
    ].copy()

    eligible = relaxed[
        relaxed["coverage_pct"] >= strict_coverage
    ].copy()

    coverage_constraint_satisfied = not eligible.empty

    if eligible.empty:
        eligible = relaxed.copy()

    eligible["_mae_sort"] = eligible["mae"].fillna(np.inf)
    eligible["_coverage_sort"] = eligible[
        "coverage_pct"
    ].fillna(-np.inf)

    if coverage_constraint_satisfied:
        eligible = eligible.sort_values(
            [
                "_mae_sort",
                "similarity_pairwise_comparisons",
                "q",
                "L",
            ],
            ascending=True,
        )
    else:
        eligible = eligible.sort_values(
            [
                "_mae_sort",
                "_coverage_sort",
                "similarity_pairwise_comparisons",
                "q",
                "L",
            ],
            ascending=[True, False, True, True, True],
        )

    if eligible.empty:
        raise RuntimeError("No relaxed validation configuration exists.")

    selected = eligible.iloc[0]

    selected_config = {
        "q": int(selected["q"]),
        "L": int(selected["L"]),
        "method": str(selected["method"]),
        "validation_mae": float(selected["mae"]),
        "validation_rmse": float(selected["rmse"]),
        "validation_coverage_pct": float(
            selected["coverage_pct"]
        ),
        "strict_validation_coverage_pct": strict_coverage,
        "coverage_constraint_satisfied": (
            coverage_constraint_satisfied
        ),
        "selection_rule": (
            "Lowest validation MAE among relaxed configurations "
            "whose coverage is at least strict validation coverage; "
            "ties are resolved by fewer candidate comparisons, then "
            "smaller q, then smaller L. If no relaxed configuration "
            "meets the strict coverage threshold, choose lowest MAE, "
            "then higher coverage, then lower comparisons."
        ),
    }

    grid.to_csv(
        OUTPUT_DIR / "validation_grid.csv",
        index=False,
    )

    pd.concat(
        prediction_frames,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False,
    )

    pd.concat(
        cluster_cost_frames,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "validation_cluster_computation_details.csv",
        index=False,
    )

    pd.concat(
        detail_frames,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "validation_neighbor_details.csv",
        index=False,
    )

    save_json(
        selected_config,
        OUTPUT_DIR / "selected_configuration.json",
    )

    print("\nVALIDATION RESULTS")
    display_columns = [
        "method",
        "n_requested",
        "n_predicted",
        "coverage_pct",
        "mae",
        "rmse",
        "similarity_pairwise_comparisons",
        "similarity_total_seconds",
    ]

    print(
        grid[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nSelected configuration:")
    print(json.dumps(selected_config, indent=2))

    return selected_config


# ---------------------------------------------------------------------
# Final test experiment
# ---------------------------------------------------------------------

def run_final_test(split, target_ids, selected_config):
    print("\n" + "=" * 72)
    print("PHASE 2 - FINAL TEST EVALUATION")
    print("=" * 72)

    R_train = split.matrix("train")

    test_u, test_i, test_r = get_partition_pairs(
        split,
        "test",
        target_ids,
    )

    if len(test_u) == 0:
        raise RuntimeError("No test pairs for target users.")

    print(f"Train matrix: {R_train.shape}")
    print(f"Test pairs: {len(test_u):,}")
    print(
        f"Selected boundary relaxation: "
        f"q={selected_config['q']}, L={selected_config['L']}"
    )

    cluster_data = get_features_and_clusters(
        R_train,
        split.n_users,
    )

    labels = cluster_data["labels"]
    model = cluster_data["model"]

    nearest = get_nearest_clusters(model)

    means = get_user_means(R_train)

    all_metrics = []
    all_predictions = []
    all_per_user = []
    all_neighbor_details = []
    all_cluster_costs = []

    # Global CF.
    print("\nComputing Global CF on TEST...")

    global_nb, global_cost = build_global_neighborhoods(
        R_train,
        target_ids,
    )

    metric, per_user, predictions = evaluate_configuration(
        "global_cf",
        R_train,
        means,
        test_u,
        test_i,
        test_r,
        global_nb,
        global_cost,
    )

    all_metrics.append(metric)
    all_per_user.append(per_user)
    all_predictions.append(predictions)

    # Strict CF.
    print("Computing Strict CF on TEST...")

    strict_data, strict_cluster_costs, strict_cost = (
        compute_candidate_results(
            R_train,
            target_ids,
            labels,
            nearest,
            q=0,
        )
    )

    strict_nb, strict_details, strict_neighborhood_seconds = (
        build_relaxed_neighborhoods(
            strict_data,
            labels,
            q=0,
            external_limit=0,
        )
    )

    strict_cost["neighborhood_build_seconds"] = (
        strict_neighborhood_seconds
    )

    metric, per_user, predictions = evaluate_configuration(
        "strict_cf",
        R_train,
        means,
        test_u,
        test_i,
        test_r,
        strict_nb,
        strict_cost,
    )

    all_metrics.append(metric)
    all_per_user.append(per_user)
    all_predictions.append(predictions)

    strict_cluster_costs["method"] = "strict_cf"
    strict_details["method"] = "strict_cf"

    all_cluster_costs.append(strict_cluster_costs)
    all_neighbor_details.append(strict_details)

    # Boundary-relaxed CF with the selected q and L.
    q = int(selected_config["q"])
    L = int(selected_config["L"])

    print(f"Computing Boundary-Relaxed CF (q={q}, L={L})...")

    relaxed_data, relaxed_cluster_costs, relaxed_cost = (
        compute_candidate_results(
            R_train,
            target_ids,
            labels,
            nearest,
            q=q,
        )
    )

    relaxed_nb, relaxed_details, relaxed_neighborhood_seconds = (
        build_relaxed_neighborhoods(
            relaxed_data,
            labels,
            q=q,
            external_limit=L,
        )
    )

    relaxed_cost["neighborhood_build_seconds"] = (
        relaxed_neighborhood_seconds
    )

    metric, per_user, predictions = evaluate_configuration(
        "boundary_relaxed_cf",
        R_train,
        means,
        test_u,
        test_i,
        test_r,
        relaxed_nb,
        relaxed_cost,
    )

    all_metrics.append(metric)
    all_per_user.append(per_user)
    all_predictions.append(predictions)

    relaxed_cluster_costs["method"] = "boundary_relaxed_cf"
    relaxed_details["method"] = "boundary_relaxed_cf"

    all_cluster_costs.append(relaxed_cluster_costs)
    all_neighbor_details.append(relaxed_details)

    # Combine outputs.
    metrics = pd.DataFrame(all_metrics)
    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )
    per_user = pd.concat(
        all_per_user,
        ignore_index=True,
    )

    cluster_costs = pd.concat(
        all_cluster_costs,
        ignore_index=True,
    )

    neighbor_details = pd.concat(
        all_neighbor_details,
        ignore_index=True,
    )

    common_metrics, common_pair_count = common_pair_comparison(
        predictions
    )

    # Per-user comparison table.
    per_user_wide = per_user.pivot(
        index="user",
        columns="method",
        values="mae",
    ).reset_index()

    # Save all outputs.
    metrics.to_csv(
        OUTPUT_DIR / "test_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
    )

    per_user.to_csv(
        OUTPUT_DIR / "test_per_user_metrics.csv",
        index=False,
    )

    per_user_wide.to_csv(
        OUTPUT_DIR / "test_per_user_mae_comparison.csv",
        index=False,
    )

    common_metrics.to_csv(
        OUTPUT_DIR / "test_common_pair_metrics.csv",
        index=False,
    )

    cluster_costs.to_csv(
        OUTPUT_DIR / "test_cluster_computation_details.csv",
        index=False,
    )

    neighbor_details.to_csv(
        OUTPUT_DIR / "test_neighbor_details.csv",
        index=False,
    )

    # Summary comparisons.
    metric_lookup = metrics.set_index("method")

    global_pairs = int(
        metric_lookup.loc[
            "global_cf",
            "similarity_pairwise_comparisons",
        ]
    )

    strict_pairs = int(
        metric_lookup.loc[
            "strict_cf",
            "similarity_pairwise_comparisons",
        ]
    )

    relaxed_pairs = int(
        metric_lookup.loc[
            "boundary_relaxed_cf",
            "similarity_pairwise_comparisons",
        ]
    )

    global_seconds = float(
        metric_lookup.loc[
            "global_cf",
            "similarity_total_seconds",
        ]
    )

    strict_seconds = float(
        metric_lookup.loc[
            "strict_cf",
            "similarity_total_seconds",
        ]
    )

    relaxed_seconds = float(
        metric_lookup.loc[
            "boundary_relaxed_cf",
            "similarity_total_seconds",
        ]
    )

    comparison = {
        "strict_vs_global_comparison_reduction_pct": (
            100.0 * (1.0 - strict_pairs / global_pairs)
            if global_pairs else None
        ),
        "relaxed_vs_global_comparison_reduction_pct": (
            100.0 * (1.0 - relaxed_pairs / global_pairs)
            if global_pairs else None
        ),
        "relaxed_vs_strict_extra_comparisons": (
            relaxed_pairs - strict_pairs
        ),
        "global_vs_strict_similarity_time_speedup": (
            global_seconds / strict_seconds
            if strict_seconds > 0 else None
        ),
        "global_vs_relaxed_similarity_time_speedup": (
            global_seconds / relaxed_seconds
            if relaxed_seconds > 0 else None
        ),
        "common_pairs_predicted_by_all_methods": common_pair_count,
    }

    summary = {
        "experiment": (
            "Section 3 Part 2 - Boundary Relaxation"
        ),
        "similarity_method": SIMILARITY_METHOD,
        "significance_discount_beta": BETA,
        "maximum_neighborhood_size": NEIGHBORHOOD_SIZE,
        "selected_kmeans_k": EXPECTED_K,
        "selected_configuration": selected_config,
        "target_users": int(len(target_ids)),
        "test_pairs": int(len(test_u)),
        "same_target_users_and_test_pairs": True,
        "feature_source": "fixed TRAIN partition only",
        "feature_definitions": [
            "mean_rating",
            "log1p_rating_count",
            "rating_std",
        ],
        "standardization": "StandardScaler fitted on TRAIN only",
        "kmeans_seed": KMEANS_SEED,
        "kmeans_n_init": KMEANS_N_INIT,
        "kmeans_max_iter": KMEANS_MAX_ITER,
        "kmeans_feature_seconds": cluster_data["feature_seconds"],
        "kmeans_fit_seconds": cluster_data["kmeans_seconds"],
        "cluster_sizes": {
            str(int(k)): int(v)
            for k, v in zip(
                *np.unique(labels, return_counts=True)
            )
        },
        "methods": metrics.to_dict(orient="records"),
        "comparison": comparison,
        "common_pair_metrics": common_metrics.to_dict(
            orient="records"
        ),
        "methodology_notes": [
            "Validation tuning used SUBTRAIN for feature construction, "
            "scaling, and K-means fitting.",
            "Validation predictions used the validation partition only.",
            "Final features, scaler and K-means were refitted on TRAIN.",
            "TEST was evaluated only after selecting q and L.",
            "Nearest external clusters were determined by Euclidean "
            "distance between standardized K-means centroids.",
            "External candidates were ranked by significance-discounted "
            "mean-centered cosine similarity.",
            "Only positive finite similarities were eligible.",
            "The total neighborhood size was capped at 40.",
            "At most L external neighbors were permitted.",
            "External neighbors could displace weaker internal neighbors.",
            "All methods used the same target users and test pairs.",
            "Prediction used the existing mean-centered CF implementation.",
            "MAE and RMSE use successfully predicted pairs only; coverage "
            "is reported separately.",
            "Common-pair metrics use only pairs predicted by all three methods.",
            "Similarity engine construction, similarity computation, "
            "neighborhood construction, and prediction were timed separately.",
            "Runtime is environment-dependent.",
        ],
    }

    save_json(
        summary,
        OUTPUT_DIR / "test_experiment_summary.json",
    )

    print("\n" + "=" * 72)
    print("FINAL TEST RESULTS")
    print("=" * 72)

    display_columns = [
        "method",
        "n_requested",
        "n_predicted",
        "coverage_pct",
        "mae",
        "rmse",
        "similarity_pairwise_comparisons",
        "similarity_total_seconds",
        "prediction_seconds",
    ]

    print(
        metrics[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nComputational comparison:")
    print(json.dumps(json_safe(comparison), indent=2))

    print(f"\nCommon pairs across all methods: {common_pair_count:,}")
    print(f"\nResults saved to: {OUTPUT_DIR.resolve()}")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    overall_start = time.perf_counter()

    print("=" * 72)
    print("SECTION 3 PART 2 - BOUNDARY RELAXATION")
    print("=" * 72)

    print(f"Similarity: {SIMILARITY_METHOD}")
    print(f"Beta: {BETA}")
    print(f"Maximum neighborhood size: {NEIGHBORHOOD_SIZE}")
    print(f"K-means K: {EXPECTED_K}")
    print(f"External cluster candidates: {EXTERNAL_CLUSTER_COUNTS}")
    print(f"External neighbor limits: {EXTERNAL_NEIGHBOR_LIMITS}")

    split = get_split(force=False)

    target_users = select_target_users(
        split,
        force=False,
    )

    target_ids = target_users["user_idx"].to_numpy(
        dtype=np.int64
    )

    if len(target_ids) != 30:
        raise ValueError(
            f"Expected 30 fixed target users, found {len(target_ids)}."
        )

    if len(np.unique(target_ids)) != len(target_ids):
        raise ValueError("Duplicate target users found.")

    print(f"\nUsers: {split.n_users:,}")
    print(f"Items: {split.n_items:,}")
    print(f"Fixed target users: {len(target_ids)}")

    # Validation selection.
    selected_config = run_validation(
        split,
        target_ids,
    )

    # Final test.
    run_final_test(
        split,
        target_ids,
        selected_config,
    )

    elapsed = time.perf_counter() - overall_start

    save_json(
        {
            "total_elapsed_seconds": elapsed,
            "selected_configuration": selected_config,
            "output_directory": str(OUTPUT_DIR.resolve()),
        },
        OUTPUT_DIR / "run_summary.json",
    )

    print("\n" + "=" * 72)
    print("BOUNDARY RELAXATION EXPERIMENT COMPLETED")
    print("=" * 72)
    print(f"Total elapsed: {elapsed:.2f} seconds")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
