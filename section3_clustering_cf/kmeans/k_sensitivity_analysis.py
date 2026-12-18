# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121


"""
AIE425 - Intelligent Recommender Systems
Section 3 - Part 3: Computational Complexity Challenge

Task 9: Effect of Increasing the Number of Clusters (K)

Methodology:
- Build user features using SUBTRAIN only.
- Fit StandardScaler and KMeans using SUBTRAIN only.
- Evaluate strict cluster-restricted CF on VALIDATION only.
- Keep the same 30 target users and validation pairs for every K.
- Do not use TEST for model selection or sensitivity analysis.

Run from project root:
    py -m section3_clustering_cf.kmeans.k_sensitivity_analysis
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from utils import config as C
from utils.data_loader import get_split, user_stats
from utils.target_users import select_target_users
from utils.similarity import (
    UserSimilarityEngine,
    build_neighborhoods,
)
from utils.prediction import get_user_means, predict_pairs
from utils.metrics import (
    compute_metrics,
    per_user_metrics,
    common_pair_metrics,
)


# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

SEED = int(C.SEED)

K_VALUES = tuple(int(k) for k in C.KMEANS_K_VALUES)

SIMILARITY_METHOD = C.SIM_MC_COSINE
BETA = 40
NEIGHBORHOOD_SIZE = 40
CHUNK_SIZE = 10

SILHOUETTE_SAMPLE_SIZE = 5000

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "section3_k_sensitivity"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def build_subtrain_features(split):
    """
    Build user features from SUBTRAIN observations only.

    Users with zero SUBTRAIN ratings are excluded because their
    mean and standard deviation are undefined and they cannot
    act as CF neighbors in the SUBTRAIN matrix.

    Global user indices are preserved.
    """

    R_subtrain = split.matrix("subtrain")

    stats = user_stats(R_subtrain)

    counts = np.asarray(
        stats["count"],
        dtype=np.int64
    )

    means = np.asarray(
        stats["mean"],
        dtype=float
    )

    stds = np.asarray(
        stats["std"],
        dtype=float
    )

    active_mask = counts > 0

    active_ids = np.flatnonzero(
        active_mask
    ).astype(np.int64)

    features = pd.DataFrame({
        "user_idx": active_ids,
        "user_id": split.user_ids[active_ids].astype(np.int64),
        "mean_rating": means[active_ids],
        "log1p_rating_count": np.log1p(
            counts[active_ids].astype(float)
        ),
        "rating_std": stds[active_ids],
        "rating_count": counts[active_ids],
    })

    feature_columns = [
        "mean_rating",
        "log1p_rating_count",
        "rating_std",
    ]

    values = features[
        feature_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite SUBTRAIN user features detected."
        )

    return features


def standardize_features(features):
    """
    Fit Z-score StandardScaler on SUBTRAIN features only.
    """

    feature_columns = [
        "mean_rating",
        "log1p_rating_count",
        "rating_std",
    ]

    scaler = StandardScaler()

    X = scaler.fit_transform(
        features[feature_columns].to_numpy(dtype=float)
    )

    if not np.isfinite(X).all():
        raise ValueError(
            "Standardized features contain non-finite values."
        )

    return X, scaler


# ============================================================
# K-MEANS
# ============================================================

def fit_kmeans_for_k(X, k):
    """
    Fit one KMeans model using the original project settings.
    """

    if k < 2 or k >= len(X):
        raise ValueError(
            f"Invalid K={k} for {len(X)} active users."
        )

    start = time.perf_counter()

    model = KMeans(
        n_clusters=k,
        random_state=SEED,
        n_init=10,
        max_iter=300,
        algorithm="lloyd",
    )

    labels = model.fit_predict(X)

    fit_seconds = (
        time.perf_counter() - start
    )

    silhouette_start = time.perf_counter()

    sample_size = min(
        SILHOUETTE_SAMPLE_SIZE,
        len(X)
    )

    silhouette = silhouette_score(
        X,
        labels,
        sample_size=sample_size,
        random_state=SEED,
        metric="euclidean",
    )

    silhouette_seconds = (
        time.perf_counter() - silhouette_start
    )

    sizes = np.bincount(
        labels,
        minlength=k
    )

    return {
        "model": model,
        "labels": labels.astype(np.int32),
        "fit_seconds": float(fit_seconds),
        "silhouette": float(silhouette),
        "silhouette_seconds": float(silhouette_seconds),
        "wcss": float(model.inertia_),
        "min_cluster_size": int(sizes.min()),
        "max_cluster_size": int(sizes.max()),
        "mean_cluster_size": float(sizes.mean()),
        "cluster_sizes": sizes,
    }


# ============================================================
# VALIDATION PAIRS
# ============================================================

def get_target_validation_pairs(split, target_users):
    """
    Return validation pairs belonging to the fixed 30 target users.
    """

    target_ids = target_users[
        "user_idx"
    ].to_numpy(dtype=np.int64)

    val_u, val_i, val_r = split.pairs("val")

    keep = np.isin(
        val_u,
        target_ids
    )

    return (
        target_ids,
        val_u[keep],
        val_i[keep],
        val_r[keep],
    )


# ============================================================
# STRICT CLUSTER-RESTRICTED SIMILARITY
# ============================================================

def build_strict_neighborhoods(
    R_subtrain,
    target_ids,
    active_user_ids,
    labels,
):
    """
    Compute target-user similarities only against members
    of the same KMeans cluster.

    The similarity engine receives local cluster rows but
    user_ids=member_ids preserves global matrix indices.
    """

    neighborhoods = {}

    cluster_records = []

    total_engine_build = 0.0
    total_similarity = 0.0
    total_neighborhood = 0.0

    total_comparisons = 0
    total_overlap = 0

    # Map global user_idx -> cluster label.
    global_labels = np.full(
        R_subtrain.shape[0],
        -1,
        dtype=np.int32
    )

    global_labels[active_user_ids] = labels

    target_labels = global_labels[target_ids]

    if np.any(target_labels < 0):
        raise ValueError(
            "A target user has no SUBTRAIN cluster assignment."
        )

    for cluster_id in np.unique(target_labels):

        cluster_targets = target_ids[
            target_labels == cluster_id
        ]

        member_ids = active_user_ids[
            labels == cluster_id
        ]

        if len(member_ids) == 0:
            raise RuntimeError(
                f"Cluster {cluster_id} has no members."
            )

        cluster_start = time.perf_counter()

        # Preserve global user indices.
        R_cluster = R_subtrain[member_ids]

        engine = UserSimilarityEngine(
            R_cluster,
            user_ids=member_ids,
        )

        engine_build_seconds = float(
            engine.build_seconds
        )

        similarity_start = time.perf_counter()

        results = engine.compute(
            R_subtrain[cluster_targets],
            cluster_targets,
            methods=(SIMILARITY_METHOD,),
            chunk=CHUNK_SIZE,
        )

        similarity_seconds = float(
            time.perf_counter() - similarity_start
        )

        sim_result = results[
            SIMILARITY_METHOD
        ]

        neighborhood_start = time.perf_counter()

        cluster_neighborhoods = build_neighborhoods(
            sim_result,
            k=NEIGHBORHOOD_SIZE,
            beta=BETA,
        )

        neighborhood_seconds = float(
            time.perf_counter() - neighborhood_start
        )

        neighborhoods.update(
            cluster_neighborhoods
        )

        comparisons = int(
            sim_result.n_pairs_attempted
        )

        overlap = int(
            sim_result.n_pairs_with_overlap
        )

        total_engine_build += engine_build_seconds
        total_similarity += similarity_seconds
        total_neighborhood += neighborhood_seconds

        total_comparisons += comparisons
        total_overlap += overlap

        cluster_records.append({
            "k": None,
            "cluster": int(cluster_id),
            "n_cluster_users": int(len(member_ids)),
            "n_target_users": int(len(cluster_targets)),
            "pairwise_comparisons": comparisons,
            "comparisons_with_overlap": overlap,
            "engine_build_seconds": engine_build_seconds,
            "similarity_seconds": similarity_seconds,
            "neighborhood_seconds": neighborhood_seconds,
            "cluster_total_seconds": float(
                time.perf_counter() - cluster_start
            ),
        })

    cost = {
        "engine_build_seconds": float(total_engine_build),
        "similarity_seconds": float(total_similarity),
        "similarity_total_seconds": float(
            total_engine_build + total_similarity
        ),
        "neighborhood_build_seconds": float(
            total_neighborhood
        ),
        "pairwise_comparisons": int(total_comparisons),
        "comparisons_with_overlap": int(total_overlap),
    }

    return neighborhoods, cost, cluster_records


# ============================================================
# VALIDATION EVALUATION
# ============================================================

def evaluate_k(
    k,
    split,
    X,
    features,
    target_ids,
    val_u,
    val_i,
    val_r,
    R_subtrain,
    means,
):
    """
    Fit KMeans for one K, build strict CF neighborhoods,
    and evaluate predictions on the same validation pairs.
    """

    print("\n" + "-" * 72)
    print(f"VALIDATION EXPERIMENT - K={k}")
    print("-" * 72)

    overall_start = time.perf_counter()

    # 1. KMeans.
    kmeans_result = fit_kmeans_for_k(
        X,
        k
    )

    labels = kmeans_result["labels"]

    active_user_ids = features[
        "user_idx"
    ].to_numpy(dtype=np.int64)

    # 2. Strict cluster-restricted similarities.
    neighborhoods, cost, cluster_records = (
        build_strict_neighborhoods(
            R_subtrain=R_subtrain,
            target_ids=target_ids,
            active_user_ids=active_user_ids,
            labels=labels,
        )
    )

    # 3. Predict the identical validation pairs.
    prediction_start = time.perf_counter()

    predictions = predict_pairs(
        R=R_subtrain,
        means=means,
        test_u=val_u,
        test_i=val_i,
        test_r=val_r,
        neighborhoods=neighborhoods,
        clip=False,
    )

    prediction_seconds = float(
        time.perf_counter() - prediction_start
    )

    # 4. Accuracy and coverage.
    metric = compute_metrics(
        predictions["actual"],
        predictions["pred"],
    )

    per_user = per_user_metrics(
        predictions["user"],
        predictions["actual"],
        predictions["pred"],
    )

    # 5. Cluster-level information.
    sizes = kmeans_result["cluster_sizes"]

    total_seconds = float(
        time.perf_counter() - overall_start
    )

    metric_row = {
        "k": int(k),

        "n_clusters": int(k),
        "n_active_users": int(len(features)),

        "wcss": kmeans_result["wcss"],
        "silhouette": kmeans_result["silhouette"],
        "silhouette_sample_size": int(
            min(SILHOUETTE_SAMPLE_SIZE, len(X))
        ),

        "min_cluster_size": kmeans_result["min_cluster_size"],
        "max_cluster_size": kmeans_result["max_cluster_size"],
        "mean_cluster_size": kmeans_result["mean_cluster_size"],
        # Preserve every SUBTRAIN-fitted cluster size so Part 3 theoretical
        # complexity calculations use the exact same labels as validation.
        "cluster_sizes_subtrain": kmeans_result["cluster_sizes"].astype(int).tolist(),

        "n_requested": int(metric["n_requested"]),
        "n_predicted": int(metric["n_predicted"]),
        "coverage_pct": float(metric["coverage_pct"]),
        "mae": float(metric["mae"]),
        "rmse": float(metric["rmse"]),

        "kmeans_fit_seconds": kmeans_result["fit_seconds"],
        "silhouette_seconds": kmeans_result["silhouette_seconds"],

        "similarity_engine_build_seconds": cost[
            "engine_build_seconds"
        ],

        "similarity_computation_seconds": cost[
            "similarity_seconds"
        ],

        "similarity_total_seconds": cost[
            "similarity_total_seconds"
        ],

        "neighborhood_build_seconds": cost[
            "neighborhood_build_seconds"
        ],

        "prediction_seconds": prediction_seconds,

        "similarity_pairwise_comparisons": cost[
            "pairwise_comparisons"
        ],

        "comparisons_with_overlap": cost[
            "comparisons_with_overlap"
        ],

        "total_experiment_seconds": total_seconds,
    }

    # Add K to cluster-level details.
    for record in cluster_records:
        record["k"] = int(k)

    predictions.insert(
        0,
        "k",
        int(k)
    )

    per_user.insert(
        0,
        "k",
        int(k)
    )

    print(
        f"Clusters: {k} | "
        f"Sizes: {sizes.min()}..{sizes.max()} | "
        f"Silhouette: {metric_row['silhouette']:.4f}"
    )

    print(
        f"Validation: {metric_row['n_predicted']}/"
        f"{metric_row['n_requested']} predictions | "
        f"Coverage={metric_row['coverage_pct']:.2f}% | "
        f"MAE={metric_row['mae']:.6f} | "
        f"RMSE={metric_row['rmse']:.6f}"
    )

    print(
        f"Comparisons: {cost['pairwise_comparisons']:,} | "
        f"Similarity time: "
        f"{cost['similarity_total_seconds']:.4f}s | "
        f"Prediction time: {prediction_seconds:.4f}s"
    )

    return (
        metric_row,
        predictions,
        per_user,
        cluster_records,
    )


# ============================================================
# OUTPUTS AND PLOTS
# ============================================================

def save_plots(metrics):
    """
    Save validation accuracy, coverage and computational
    efficiency plots.
    """

    # Accuracy and coverage.
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    axes[0].plot(
        metrics["k"],
        metrics["mae"],
        marker="o",
        label="MAE"
    )

    axes[0].plot(
        metrics["k"],
        metrics["rmse"],
        marker="s",
        label="RMSE"
    )

    axes[0].set_xlabel("Number of clusters (K)")
    axes[0].set_ylabel("Error")
    axes[0].set_title("Validation Accuracy vs K")
    axes[0].set_xticks(metrics["k"])
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        metrics["k"],
        metrics["coverage_pct"],
        marker="o"
    )

    axes[1].set_xlabel("Number of clusters (K)")
    axes[1].set_ylabel("Prediction coverage (%)")
    axes[1].set_title("Validation Coverage vs K")
    axes[1].set_xticks(metrics["k"])
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()

    accuracy_plot = (
        OUTPUT_DIR / "k_sensitivity_accuracy_coverage.png"
    )

    fig.savefig(
        accuracy_plot,
        dpi=200
    )

    plt.close(fig)

    # Computational efficiency.
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    axes[0].plot(
        metrics["k"],
        metrics["similarity_total_seconds"],
        marker="o",
        label="Similarity time"
    )

    axes[0].plot(
        metrics["k"],
        metrics["prediction_seconds"],
        marker="s",
        label="Prediction time"
    )

    axes[0].set_xlabel("Number of clusters (K)")
    axes[0].set_ylabel("Seconds")
    axes[0].set_title("Runtime vs K")
    axes[0].set_xticks(metrics["k"])
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        metrics["k"],
        metrics["similarity_pairwise_comparisons"],
        marker="o"
    )

    axes[1].set_xlabel("Number of clusters (K)")
    axes[1].set_ylabel("Pairwise comparisons")
    axes[1].set_title("Similarity Comparisons vs K")
    axes[1].set_xticks(metrics["k"])
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()

    efficiency_plot = (
        OUTPUT_DIR / "k_sensitivity_efficiency.png"
    )

    fig.savefig(
        efficiency_plot,
        dpi=200
    )

    plt.close(fig)

    return accuracy_plot, efficiency_plot


def save_json(data, path):
    """
    Convert NumPy types and non-finite values before JSON export.
    """

    def clean(value):
        if isinstance(value, dict):
            return {
                str(k): clean(v)
                for k, v in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [
                clean(v)
                for v in value
            ]

        if isinstance(value, (np.integer,)):
            return int(value)

        if isinstance(value, (np.floating, float)):
            return (
                float(value)
                if np.isfinite(value)
                else None
            )

        if isinstance(value, np.ndarray):
            return clean(value.tolist())

        return value

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            clean(data),
            file,
            indent=4,
            allow_nan=False
        )


# ============================================================
# MAIN
# ============================================================

def main():

    experiment_start = time.perf_counter()

    print("=" * 76)
    print("SECTION 3 PART 3 - TASK 9")
    print("EFFECT OF INCREASING THE NUMBER OF CLUSTERS (K)")
    print("=" * 76)

    print(f"K values: {K_VALUES}")
    print(f"Seed: {SEED}")
    print(f"Similarity: {SIMILARITY_METHOD}")
    print(f"Beta: {BETA}")
    print(f"Neighborhood size: {NEIGHBORHOOD_SIZE}")

    # --------------------------------------------------------
    # 1. Load the fixed split and fixed target users.
    # --------------------------------------------------------

    split = get_split(force=False)

    target_users = select_target_users(
        split,
        force=False
    )

    target_ids, val_u, val_i, val_r = (
        get_target_validation_pairs(
            split,
            target_users
        )
    )

    if len(target_ids) != C.N_TARGET_USERS:
        raise ValueError(
            f"Expected {C.N_TARGET_USERS} target users, "
            f"found {len(target_ids)}."
        )

    if len(val_u) == 0:
        raise ValueError(
            "No validation pairs found for the target users."
        )

    print(
        f"\nFixed split loaded: "
        f"{split.n_users:,} users x {split.n_items:,} items"
    )

    print(f"Target users: {len(target_ids)}")
    print(f"Validation pairs: {len(val_u):,}")

    # --------------------------------------------------------
    # 2. Build SUBTRAIN-only features and scaler.
    # --------------------------------------------------------

    print("\nBuilding user features from SUBTRAIN only...")

    features = build_subtrain_features(split)

    X, scaler = standardize_features(
        features
    )

    active_user_ids = features[
        "user_idx"
    ].to_numpy(dtype=np.int64)

    if not np.isin(
        target_ids,
        active_user_ids
    ).all():
        missing = target_ids[
            ~np.isin(target_ids, active_user_ids)
        ]

        raise ValueError(
            "Some target users have no SUBTRAIN ratings: "
            f"{missing.tolist()}"
        )

    print(
        f"Active users with SUBTRAIN ratings: "
        f"{len(features):,}"
    )

    print(
        "Feature construction and scaling completed "
        "without using validation or test ratings."
    )

    # Save feature records for reproducibility.
    features.to_csv(
        OUTPUT_DIR / "user_features_subtrain_only.csv",
        index=False
    )

    scaled_features = pd.DataFrame(
        X,
        columns=[
            "z_mean_rating",
            "z_log1p_rating_count",
            "z_rating_std",
        ]
    )

    scaled_features.insert(
        0,
        "user_id",
        features["user_id"].to_numpy()
    )

    scaled_features.insert(
        0,
        "user_idx",
        features["user_idx"].to_numpy()
    )

    scaled_features.to_csv(
        OUTPUT_DIR / "user_features_subtrain_zscore.csv",
        index=False
    )

    # --------------------------------------------------------
    # 3. Prepare the SUBTRAIN CF matrix.
    # --------------------------------------------------------

    R_subtrain = split.matrix("subtrain")

    means = get_user_means(
        R_subtrain
    )

    # --------------------------------------------------------
    # 4. Evaluate every K on identical validation pairs.
    # --------------------------------------------------------

    metric_rows = []
    prediction_frames = []
    per_user_frames = []
    cluster_frames = []

    for k in K_VALUES:

        (
            metric_row,
            predictions,
            per_user,
            cluster_records,
        ) = evaluate_k(
            k=k,
            split=split,
            X=X,
            features=features,
            target_ids=target_ids,
            val_u=val_u,
            val_i=val_i,
            val_r=val_r,
            R_subtrain=R_subtrain,
            means=means,
        )

        metric_rows.append(metric_row)
        prediction_frames.append(predictions)
        per_user_frames.append(per_user)
        cluster_frames.extend(cluster_records)

    metrics = (
        pd.DataFrame(metric_rows)
        .sort_values("k")
        .reset_index(drop=True)
    )

    predictions_all = pd.concat(
        prediction_frames,
        ignore_index=True
    )

    per_user_all = pd.concat(
        per_user_frames,
        ignore_index=True
    )

    cluster_details = pd.DataFrame(
        cluster_frames
    )

    # --------------------------------------------------------
    # 5. Compare all K values on common validation pairs.
    # --------------------------------------------------------

    prediction_map = {}

    for k in K_VALUES:

        current = predictions_all[
            predictions_all["k"] == k
        ]

        prediction_map[f"K={k}"] = (
            current["pred"].to_numpy(dtype=float)
        )

    common_metrics = common_pair_metrics(
        actual=val_r,
        predictions=prediction_map
    )

    # --------------------------------------------------------
    # 6. Save outputs.
    # --------------------------------------------------------

    metrics_path = (
        OUTPUT_DIR / "k_sensitivity_validation_metrics.csv"
    )

    predictions_path = (
        OUTPUT_DIR / "k_sensitivity_validation_predictions.csv"
    )

    per_user_path = (
        OUTPUT_DIR / "k_sensitivity_per_user_metrics.csv"
    )

    common_path = (
        OUTPUT_DIR / "k_sensitivity_common_pairs.csv"
    )

    cluster_path = (
        OUTPUT_DIR / "k_sensitivity_cluster_details.csv"
    )

    targets_path = (
        OUTPUT_DIR / "k_sensitivity_target_users.csv"
    )

    metrics.to_csv(
        metrics_path,
        index=False
    )

    predictions_all.to_csv(
        predictions_path,
        index=False
    )

    per_user_all.to_csv(
        per_user_path,
        index=False
    )

    common_metrics.to_csv(
        common_path,
        index=False
    )

    cluster_details.to_csv(
        cluster_path,
        index=False
    )

    target_users.to_csv(
        targets_path,
        index=False
    )

    accuracy_plot, efficiency_plot = save_plots(
        metrics
    )

    # --------------------------------------------------------
    # 7. Save experiment summary.
    # --------------------------------------------------------

    best_mae_row = metrics.loc[
        metrics["mae"].idxmin()
    ]

    best_rmse_row = metrics.loc[
        metrics["rmse"].idxmin()
    ]

    best_coverage_row = metrics.loc[
        metrics["coverage_pct"].idxmax()
    ]

    summary = {
        "experiment": (
            "Section 3 Part 3 - Task 9 - "
            "Effect of Increasing K"
        ),

        "data_protocol": {
            "feature_source": "subtrain_only",
            "scaler_fit_source": "subtrain_only",
            "kmeans_fit_source": "subtrain_only",
            "cf_training_source": "subtrain_only",
            "evaluation_source": "validation_only",
            "test_used": False,
        },

        "settings": {
            "seed": SEED,
            "k_values": list(K_VALUES),
            "features": [
                "mean_rating",
                "log1p_rating_count",
                "rating_std",
            ],
            "scaling": "StandardScaler Z-score",
            "similarity": SIMILARITY_METHOD,
            "beta": BETA,
            "neighborhood_size": NEIGHBORHOOD_SIZE,
            "silhouette_sample_size": SILHOUETTE_SAMPLE_SIZE,
            "kmeans_n_init": 10,
            "kmeans_max_iter": 300,
            "kmeans_algorithm": "lloyd",
        },

        "evaluation": {
            "target_users": int(len(target_ids)),
            "validation_pairs": int(len(val_u)),
            "same_target_users_for_all_k": True,
            "same_validation_pairs_for_all_k": True,
            "mae_rmse_on_successful_predictions_only": True,
            "coverage_reported_separately": True,
        },

        "best_validation_results": {
            "lowest_mae_k": int(best_mae_row["k"]),
            "lowest_mae": float(best_mae_row["mae"]),

            "lowest_rmse_k": int(best_rmse_row["k"]),
            "lowest_rmse": float(best_rmse_row["rmse"]),

            "highest_coverage_k": int(best_coverage_row["k"]),
            "highest_coverage_pct": float(
                best_coverage_row["coverage_pct"]
            ),
        },

        "common_pair_metrics": common_metrics.to_dict(
            orient="records"
        ),

        "methodology_notes": [
            "All user features were calculated from SUBTRAIN only.",
            "StandardScaler was fitted on SUBTRAIN features only.",
            "KMeans was fitted on SUBTRAIN features only.",
            "The same fixed 30 target users were used for every K.",
            "The same validation user-item pairs were evaluated for every K.",
            "Strict cluster-restricted similarity was computed independently inside each cluster.",
            "Global user indices were preserved when constructing cluster similarity engines.",
            "Mean-centered cosine, beta=40, and maximum neighborhood size=40 were fixed across experiments.",
            "MAE and RMSE use successfully predicted pairs only.",
            "Coverage uses all requested validation pairs.",
            "Common-pair metrics compare K values on the same successfully predicted validation pairs.",
            "The test partition was not used in this sensitivity experiment.",
            "Similarity runtime is engine construction plus similarity computation; neighborhood construction is reported separately.",
            "Runtime measurements may vary between executions and hardware conditions.",
        ],

        "output_files": [
            metrics_path.name,
            predictions_path.name,
            per_user_path.name,
            common_path.name,
            cluster_path.name,
            targets_path.name,
            accuracy_plot.name,
            efficiency_plot.name,
        ],

        "elapsed_seconds": float(
            time.perf_counter() - experiment_start
        ),
    }

    summary_path = (
        OUTPUT_DIR / "k_sensitivity_summary.json"
    )

    save_json(
        summary,
        summary_path
    )

    # --------------------------------------------------------
    # 8. Display final results.
    # --------------------------------------------------------

    display_columns = [
        "k",
        "silhouette",
        "min_cluster_size",
        "max_cluster_size",
        "n_predicted",
        "coverage_pct",
        "mae",
        "rmse",
        "similarity_pairwise_comparisons",
        "similarity_total_seconds",
        "prediction_seconds",
    ]

    print("\n" + "=" * 100)
    print("FINAL K SENSITIVITY - VALIDATION RESULTS")
    print("=" * 100)

    print(
        metrics[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}"
        )
    )

    print("\nCOMMON VALIDATION PAIRS")
    print(
        common_metrics.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nBest validation MAE:")
    print(
        f"K={int(best_mae_row['k'])} | "
        f"MAE={best_mae_row['mae']:.6f}"
    )

    print("\nBest validation RMSE:")
    print(
        f"K={int(best_rmse_row['k'])} | "
        f"RMSE={best_rmse_row['rmse']:.6f}"
    )

    print("\nHighest validation coverage:")
    print(
        f"K={int(best_coverage_row['k'])} | "
        f"Coverage={best_coverage_row['coverage_pct']:.4f}%"
    )

    print("\nResults saved in:")
    print(OUTPUT_DIR.resolve())

    print("\nSummary:")
    print(summary_path)

    print(
        f"\nTotal elapsed: "
        f"{time.perf_counter() - experiment_start:.2f}s"
    )


if __name__ == "__main__":
    main()
